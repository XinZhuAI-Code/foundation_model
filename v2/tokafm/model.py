"""TokaFM 三模态编码器与 Query 解码器。入口为 TokaFM.forward；推理时可在 eval 模式复用 encode 返回的缓存。

形状从左到右表示各轴，[] 表示标量张量，… 表示原样保留的前置维度。
B 是窗口数；m=0/1/2 分别表示标量、一维剖面、二维场。一个分支包含整个批次的一个模态。
C_m 是遮蔽后该模态输入条目数的批内最大值，R_m 是该模态请求条目数的批内最大值。
S_m 表示空间轴：0D 无空间轴，1D 为 (65,)，2D 为 (65, 65)，顺序是 Z、R。
形状中的 *S_m 表示展开这些轴。如 [B, C_m, *S_m, 10] 在 0D 分支就是 [B, C_0, 10]。
P_m 是一个完整条目的块数，依次为 1、13、169；U_m = POINTS[m] 是每块数值个数，
依次为 10、50、250（每块 1、5 或 5×5 个空间点，每点 10 个时间槽）。
N 是全模态可见输入 token 数的批内最大值，Q 是请求 token 数的批内最大值。
nk、nq 是单窗实际有效的编码行数和 Query 行数；一个完整二维场请求对应 169 行 Query。
G 是同组序列数：局部预编码时每条剖面或每个二维场各算一条，主干及解码时每个窗口算一条。
0D 直接投影，每个保留条目产生一个 token。主干把同窗各模态 token 拼成一条序列。
L 是组内序列的实际长度，Lq、Lk 分别是查询侧、键值侧长度。
D、D_dec 是编码、解码宽度，d 是当前层的宽度。H 是头数，head_dim 是每头特征数。
张量类型用 float、long、bool 表示浮点、64 位整数和布尔值；各前向层的浮点精度随模型和自动混合精度设置。
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .dataset import patchify, unpatchify, POINTS
else:
    from dataset import patchify, unpatchify, POINTS


@dataclass(frozen=True)
class ModelConfig:
    """模型配置，所有字段均为 Python 整数。
    width、dec_width 分别是编码器和解码器宽度 D、D_dec，depth、dec_depth 是各自的层数。
    ffn、dec_ffn 是各自的前馈网络隐藏宽度，head_dim 是每个注意力头的特征数。
    """
    width: int = 384
    depth: int = 12
    ffn: int = 1024
    dec_width: int = 256
    dec_depth: int = 4
    dec_ffn: int = 704
    head_dim: int = 64


PRESETS = {
    "V2-S": ModelConfig(),
    "V2-M": ModelConfig(768, 16, 2048, 384, 6, 1024),
    "V2-L": ModelConfig(1024, 24, 2688, 512, 6, 1344),
}


class RMSNorm(nn.Module):
    def __init__(self, width):
        """输入 width 为待归一化的末维宽度（整数）。创建可学习缩放 weight [width]。返回 None。"""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        """输入 x […, width]，输出同形、同 dtype 的归一化张量 […, width]。
        v、v.square() 都是 float32 […, width]；沿末维计算的均方及其逆平方根为 […, 1]。
        乘回 v 和缩放参数 weight [width] 时按末维广播。
        """
        v = x.float()
        return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6) * self.weight).to(x.dtype)


def mlp(n, d):
    """输入 n、d 分别为每行输入和输出的特征数（整数）。返回 nn.Sequential 模块。
    调用该模块时，输入 […, n] → 第一层和 SiLU 激活 […, d] → 输出 […, d]。
    两层 Linear 的 (weight, bias) 分别为 ([d, n], [d]) 和 ([d, d], [d])。
    """
    return nn.Sequential(nn.Linear(n, d), nn.SiLU(), nn.Linear(d, d))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        """输入 d 为特征宽度，hidden 为单个门控或值分支的隐藏宽度，均为整数。返回 None。
        无偏置投影 up.weight [2*hidden, d]、down.weight [d, hidden]。
        """
        super().__init__()
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        """输入 x […, d]。上投影结果 […, 2*hidden] 沿末维平分成 gate、val，各为 […, hidden]。
        激活门与 val 逐点相乘得到 […, hidden]，下投影返回 […, d]。
        """
        gate, val = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * val)


class Attention(nn.Module):
    def __init__(self, d, head_dim, layers):
        """输入 d、head_dim、layers 均为整数：总宽度、每头宽度、残差初始化使用的层数。返回 None。
        H = d // head_dim。q、k、v、out 的无偏置投影权重各为 [d, d]，
        qnorm.weight、knorm.weight 各为 [head_dim]。
        """
        super().__init__()
        if d % head_dim:
            raise ValueError("width must be divisible by head_dim")
        self.head_dim = head_dim
        self.q, self.k, self.v, self.out = [nn.Linear(d,d,bias=False) for _ in range(4)]
        self.qnorm, self.knorm = RMSNorm(head_dim), RMSNorm(head_dim)
        with torch.no_grad():
            self.out.weight.mul_(1 / math.sqrt(2 * layers))

    def forward(self, q, memory):
        """输入 q [G, Lq, d] 是查询，memory [G, Lk, d] 提供键和值。输出 [G, Lq, d]。
        拆头前查询投影为 [G, Lq, d]，键、值投影均为 [G, Lk, d]。
        拆头后 q [G, H, Lq, head_dim]，k、v 各 [G, H, Lk, head_dim]，归一化保持形状。
        每个头逻辑上计算 [G, H, Lq, Lk] 的注意力权重，融合算子可省去显式存储。
        加权结果 y [G, H, Lq, head_dim] 转置为 [G, Lq, H, head_dim]，合头回 [G, Lq, d]。
        """
        def heads(x):
            """输入为投影后的 x [G, L, d]，其中查询取 L=Lq，键和值取 L=Lk。
            拆开末维得 [G, L, H, head_dim]，交换头轴和序列轴后返回 [G, H, L, head_dim]。
            """
            return x.unflatten(-1, (-1,self.head_dim)).transpose(-3,-2)
        q = self.qnorm(heads(self.q(q)))
        k = self.knorm(heads(self.k(memory)))
        v = heads(self.v(memory))
        y = F.scaled_dot_product_attention(q,k,v)
        return self.out(y.transpose(-3,-2).flatten(-2))


class EncoderLayer(nn.Module):
    def __init__(self, d, head, hidden, layers, ways):
        """输入 d、head、hidden、layers、ways 均为整数，依次是特征宽度、每头宽度、
        前馈隐藏宽度、残差初始化使用的层数和路由数。返回 None。
        共享 Attention 的四个投影均为 [d, d]，两个头归一化权重均为 [head]。
        每条路由的两个归一化权重均为 [d]，前馈权重为 [2*hidden, d] 和 [d, hidden]。
        """
        super().__init__()
        self.attn = Attention(d, head, layers)
        self.norm1 = nn.ModuleList(RMSNorm(d) for _ in range(ways))
        self.norm2 = nn.ModuleList(RMSNorm(d) for _ in range(ways))
        self.ffn = nn.ModuleList(SwiGLU(d,hidden) for _ in range(ways))

    def forward(self, x, route=None):
        """输入 x [G, L, d]，route 为 None 或 long [G, L] 的逐 token 模态编号。输出 [G, L, d]。
        单路时 z、注意力输出、残差及前馈输出均为 [G, L, d]。
        多路时 m 为模态编号，keep = (route == m) 为 bool [G, L]；设当前选中 E 行，
        则 x[keep]、归一化和前馈后的选中行、z[keep]、y[keep] 均为 [E, d]。
        散回后的 z、y 和注意力更新后的 x 均为 [G, L, d]。
        """
        if route is None:
            z = self.norm1[0](x)
            x = x + self.attn(z,z)
            return x + self.ffn[0](self.norm2[0](x))
        z = torch.empty_like(x)
        for m,norm in enumerate(self.norm1):
            keep = route == m
            z[keep] = norm(x[keep])
        x = x + self.attn(z,z)
        y = torch.empty_like(x)
        for m,(norm,ffn) in enumerate(zip(self.norm2,self.ffn)):
            keep = route == m
            y[keep] = ffn(norm(x[keep])).to(y.dtype)
        return x + y


class CrossLayer(nn.Module):
    def __init__(self, cfg):
        """输入 cfg 为 ModelConfig，d = cfg.dec_width，返回 None。
        qnorm、kvnorm、ffnorm 的缩放参数各 [d]。注意力四个投影各 [d, d]，
        两个头归一化权重各 [cfg.head_dim]；前馈权重为 [2*cfg.dec_ffn, d] 和 [d, cfg.dec_ffn]。
        """
        super().__init__()
        d = cfg.dec_width
        self.qnorm, self.kvnorm, self.ffnorm = [RMSNorm(d) for _ in range(3)]
        self.attn = Attention(d,cfg.head_dim,cfg.dec_depth)
        self.ffn = SwiGLU(d,cfg.dec_ffn)

    def forward(self, q, kv):
        """输入 q [G, nq, D_dec]、kv [G, nk, D_dec]。输出更新后的 q [G, nq, D_dec]。
        归一化查询为 [G, nq, D_dec]，归一化记忆为 [G, nk, D_dec]。同窗每个 Query 读取全部 nk 行记忆。
        交叉注意力输出、残差、前馈层输入和前馈层输出均为 [G, nq, D_dec]。
        """
        q = q + self.attn(self.qnorm(q),self.kvnorm(kv))
        return q + self.ffn(self.ffnorm(q))


class Conditions(nn.Module):
    def __init__(self, width):
        """输入 width 为条件嵌入宽度（整数），返回 None。设备、模态角色、物理量、通道、
        时间块的嵌入表权重依次为 [6, width]、[12, width]、[160, width]、[1024, width]、
        [26, width]；频率缓冲区 freq [8]。几何 MLP 权重为 [width, 85]、[width, width]，
        偏置各 [width]。
        """
        super().__init__()
        self.device_id = nn.Embedding(6,width)
        self.mod_role = nn.Embedding(12,width)
        self.qty, self.chan = nn.Embedding(160,width), nn.Embedding(1024,width)
        self.geometry = mlp(85,width)
        self.chunk = nn.Embedding(26,width)
        nn.init.zeros_(self.chunk.weight)
        self.register_buffer("freq", torch.pi * 2. ** torch.arange(8))

    def forward(self, ids, p, *, sensor_dropout=False):
        """输入 ids 为 long […, 8]，p 为 float […, 5] 的几何坐标，sensor_dropout 为 Python 布尔值。
        ids 拆出的 dev、mod、qty、chan、role、chunk、_、has_geom 各为 […]，依次表示装置、
        模态、物理量、通道、角色、相对时间块、预测提前量（此处跳过）、有无几何信息。
        p 扩维为 […, 5, 1]，与 freq [8] 相乘得到 angle […, 5, 8]；正弦、余弦展平后
        各为 […, 40]，与原坐标拼成 features […, 85]。随机数和丢弃掩码 drop 各为 […]。
        各嵌入（含 channel）与几何投影均为 […, width]；drop、几何和时间块掩码广播前为 […, 1]。
        输出为各条件相加的嵌入 […, width]。
        """
        dev, mod, qty, chan, role, chunk, _, has_geom = ids.unbind(-1)
        angle = p.float().unsqueeze(-1) * self.freq
        features = torch.cat([p, angle.sin().flatten(-2), angle.cos().flatten(-2)],-1)
        channel = self.chan(chan)
        if sensor_dropout and self.training:
            drop = (mod == 0) & has_geom.bool() & (torch.rand_like(p[...,0]) < .15)
            channel = channel.masked_fill(drop[...,None],0)
        return (self.device_id(dev) + self.mod_role(4*mod+role) + self.qty(qty) + channel
                + self.geometry(features)*has_geom[...,None]
                + self.chunk(chunk+10)*(chunk != 0)[...,None])


class TokaFM(nn.Module):
    def __init__(self, config="V2-S", *, decoder="cross"):
        """输入 config 为 ModelConfig 或 PRESETS 字典的键；decoder 为 "cross" 或 "concat"。返回 None。
        PRESETS = {"V2-S": 小型配置, "V2-M": 中型配置, "V2-L": 大型配置}，值均为 ModelConfig。
        d=D，dd=D_dec，n=U_m。各模态内容 MLP 的权重为 [D, 2*n]、[D, D]，偏置各 [D]。
        条件嵌入和各注意力层的参数形状见 Conditions、EncoderLayer、CrossLayer 的构造说明。
        latent 归一化权重 [D]；latent 和 query_proj 的线性权重各 [D_dec, D]、偏置各 [D_dec]。
        mask_embed.weight [3, D_dec]；horizon_ticks long [4] 对应 0、10、20、50，
        horizon.weight [4, D_dec]。各模态输出头权重 [U_m, D_dec]、偏置 [U_m]。
        一、二维平滑卷积权重分别为 [1, 1, 3]、[1, 1, 3, 3]，偏置各 [1]。
        风险头权重 [1, D_dec]、偏置 [1]。
        """
        super().__init__()
        cfg = PRESETS[config] if isinstance(config,str) else config
        self.cfg = cfg
        d, dd = cfg.width, cfg.dec_width
        self.content = nn.ModuleList(mlp(2*n,d) for n in POINTS)
        self.cond = Conditions(d)
        self.local = nn.ModuleList(EncoderLayer(d,cfg.head_dim,d,cfg.depth+1,1) for _ in range(2))
        self.layers = nn.ModuleList(EncoderLayer(d,cfg.head_dim,cfg.ffn,cfg.depth,3) for _ in range(cfg.depth))
        self.latent = nn.Sequential(RMSNorm(d),nn.Linear(d,dd))
        self.query_proj = nn.Linear(d,dd)
        self.mask_embed = nn.Embedding(3,dd)
        self.register_buffer("horizon_ticks",torch.tensor([0,10,20,50]))
        self.horizon = nn.Embedding(len(self.horizon_ticks),dd)
        nn.init.zeros_(self.horizon.weight)
        if decoder not in ("cross","concat"):
            raise ValueError("decoder must be cross (main) or concat (J4)")
        self.decoder_mode = decoder
        self.decoder = nn.ModuleList(
            CrossLayer(cfg) if decoder == "cross" else
            EncoderLayer(dd,cfg.head_dim,cfg.dec_ffn,cfg.dec_depth,1)
            for _ in range(cfg.dec_depth))
        self.heads = nn.ModuleList(nn.Linear(dd,n) for n in POINTS)
        self.smooth = nn.ModuleList([nn.Conv1d(1,1,3,padding=1),nn.Conv2d(1,1,3,padding=1)])
        for conv in self.smooth:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
        self.risk = nn.Linear(dd,1)

    def _local_attention(self, m, tokens, branch, sample):
        """对同一个输入分支中的每个场单独计算注意力，将有效行原位写回 sample，返回 None。

        输入 m 为模态编号 1 或 2；tokens 和 sample 均为 float [B, N, D]。
        branch = {
            "rows": long [B, C_m, P_m]，每块对应的编码行号，
            "local_mask": bool [B, C_1, 16] 或 [B, C_2, 192]，局部有效块位，
            "value": float [B, C_m, *S_m, 10]，输入值，
            "valid": bool [B, C_m, *S_m, 10]，逐点可见位。
        }
        index 和截去对齐尾部后的 valid 都是 [B, C_m, P_m]，类型分别为 long、bool。
        lengths [B, C_m] 是各场有效块数，unique() 为 [不同长度数]。对有效长度 L 的组，
        窗口下标 b、场下标 c 各 long [G]。rows 初选 [G, P_m]，valid[b,c] 同形；
        筛选结果 [G*L] 重排为 [G, L]。b[:, None] 为 [G, 1]，与 rows 一起取出
        tokens [G, L, D]。局部层输出 [G, L, D]，写回 sample 后其整体形状仍为 [B, N, D]。
        """
        index = branch["rows"]
        valid = branch["local_mask"][...,:index.shape[-1]]
        lengths = valid.sum(-1)
        for length in lengths.unique().tolist():
            if length == 0:
                continue
            b,c = torch.where(lengths == length)
            rows = index[b,c]
            rows = rows[valid[b,c]].reshape(-1,length)
            sample[b[:,None],rows] = self.local[m-1](tokens[b[:,None],rows]).to(sample.dtype)

    def encode(self, inputs):
        """把可见输入编码成各窗口共享给所有 Query 的记忆。

        inputs = {
            "ids": long [B, N, 8]，输入 token 的八列元数据（列序见 Conditions.forward），
            "geom": float [B, N, 5]，每行五个几何分量，
            "mask": bool [B, N]，True 为有效编码行，
            "branches": [0D 分支字典, 1D 分支字典, 2D 分支字典]。
        }
        每个输入分支 = {
            "value": float [B, C_m, *S_m, 10]，输入网格，
            "valid": bool [B, C_m, *S_m, 10]，逐点可见位，
            "rows": long [B, C_m, P_m]，块对应的编码行号，-1 表示无有效行，
            "local_mask": bool [B, C_1, 16]（1D）或 [B, C_2, 192]（2D），0D 无此键。
        }

        各分支 value / valid 的三个具体形状为 [B, C_0, 10]、[B, C_1, 65, 10]、
        [B, C_2, 65, 65, 10]。tokens 和局部预编码结果 local 各为 [B, N, D]。
        对模态 m，rows [B, C_m, P_m]；设 E 为全批该模态有效块数，窗口下标 b、
        条目下标 c、块下标 k、目标行 dest 各为 long [E]。visible 和清零后的 x 均与 value 同形。
        分块结果 [B, C_m, P_m, U_m]；取有效块后数值和可见位各 [E, U_m]，拼为 features [E, 2*U_m]。
        取出的 ids [E, 8]、geom [E, 5] 产生条件嵌入 [E, D]，与内容投影相加得 emb [E, D]。
        lengths [B] 是每窗可见行数，unique() 为 [不同长度数]。对长度 L 的窗口组，
        此时 b 是窗口下标 [G]，主干输入 x [G, L, D]，route 为 long [G, L]；
        主干输出 [G, L, D] 投影为 [G, L, D_dec]，写回 kv 的有效行。

        输出元组 (kv: float [B, N, D_dec], mask: bool [B, N])；padding 对应的 kv 行保持零。
        """
        ids, mask = inputs["ids"], inputs["mask"]
        tokens = self.cond.qty.weight.new_zeros((*mask.shape,self.cfg.width))
        for m,branch in enumerate(inputs["branches"]):
            rows = branch["rows"]
            b,c,k = torch.where(rows >= 0)
            if b.numel() == 0:
                continue
            visible = branch["valid"]
            x = torch.where(visible,branch["value"],0.)
            features = torch.cat([patchify(x,m)[b,c,k], patchify(visible,m)[b,c,k].to(x.dtype)],-1)
            dest = rows[b,c,k]
            emb = self.content[m](features) + self.cond(ids[b,dest],inputs["geom"][b,dest],sensor_dropout=True)
            tokens[b,dest] = emb.to(tokens.dtype)
        local = tokens.clone()
        for m in (1,2):
            self._local_attention(m,tokens,inputs["branches"][m],local)
        kv = tokens.new_zeros((*mask.shape,self.cfg.dec_width))
        lengths = mask.sum(-1)
        for length in lengths.unique().tolist():
            if not length:
                continue
            b = torch.where(lengths == length)[0]
            x, route = local[b,:length], ids[b,:length,1]
            for layer in self.layers:
                x = layer(x,route)
            kv[b,:length] = self.latent(x).to(kv.dtype)
        return kv,mask

    def _query_states(self, cache, query):
        """输入 cache = (kv: float [B, N, D_dec], valid: bool [B, N])。
        query = {
            "ids": long [B, Q, 8]，Query 的八列元数据（列序见 Conditions.forward），
            "geom": float [B, Q, 5]，所请求块的几何分量，
            "mask": bool [B, Q]，True 为有效请求行，
            "branches": [0D 请求字典, 1D 请求字典, 2D 请求字典]。
        }
        本函数读取 ids、geom、mask；branches 中每个键值及形状见 decode。

        qmask [B, Q]；有效编码行数和请求行数各为 [B]，堆成 lengths [B, 2]，
        去重得 [不同长度组合数, 2]，每对整数依次为 nk、nq。组内窗口下标 b 为 long [G]。
        ids [G, nq, 8]、几何 [G, nq, 5] 生成条件嵌入 [G, nq, D]，投影为 [G, nq, D_dec]。
        模态编号、提前量 h 和提前量表下标各 [G, nq]；相应嵌入各 [G, nq, D_dec]，
        提前量有效掩码扩维为 [G, nq, 1]。最终查询 q [G, nq, D_dec]，记忆 memory [G, nk, D_dec]。
        拼接解码时 tokens [G, nk+nq, D_dec]，取最后 nq 行；交叉解码时每层直接输出 [G, nq, D_dec]。
        返回 states: float [B, Q, D_dec]。无有效编码输入的窗口和补齐的 Query 行保持零。
        """
        kv, valid = cache
        qmask = query["mask"]
        states = kv.new_zeros((*qmask.shape,self.cfg.dec_width))
        lengths = torch.stack([valid.sum(-1),qmask.sum(-1)],-1)
        for nk,nq in lengths.unique(dim=0).tolist():
            if not nk or not nq:
                continue
            b = torch.where((lengths[:,0]==nk) & (lengths[:,1]==nq))[0]
            ids = query["ids"][b,:nq]
            q = self.query_proj(self.cond(ids,query["geom"][b,:nq])) + self.mask_embed(ids[...,1])
            h = ids[...,6]
            q = q + self.horizon(torch.searchsorted(self.horizon_ticks,h.contiguous()))*(h != 0)[...,None]
            memory = kv[b,:nk]
            if self.decoder_mode == "concat":
                tokens = torch.cat([memory,q],dim=1)
                for layer in self.decoder:
                    tokens = layer(tokens)
                q = tokens[:,nk:]
            else:
                for layer in self.decoder:
                    q = layer(q,memory)
            states[b,:nq] = q.to(states.dtype)
        return states

    def decode(self, cache, query):
        """输入 cache = (kv: float [B, N, D_dec], 有效编码行掩码: bool [B, N])。
        query = {
            "ids": long [B, Q, 8]，Query 的八列元数据（列序见 Conditions.forward），
            "geom": float [B, Q, 5]，所请求块的几何分量，
            "mask": bool [B, Q]，True 为有效请求行，
            "branches": [0D 请求字典, 1D 请求字典, 2D 请求字典]。
        }
        每个请求分支 = {
            "rows": long [B, R_m, P_m]，请求块对应的 Query 行号，填充处为 -1，
            "value": float [B, R_m, *S_m, 10]，目标网格，
            "valid": bool [B, R_m, *S_m, 10]，目标逐点有效位，
            "score": bool [B, R_m, *S_m, 10]，要计分的位置，
            "weight": float [B, R_m, *S_m, 10]，逐点监督权重，
            "kind": long [B, R_m]，条目的损失类型编号。
        }
        此处按 rows 把有效 Query 行还原到空间网格；监督字段供损失函数读取。

        states [B, Q, D_dec]，has_inputs 为 bool [B]；rows[..., 0] 和 active 均为 [B, R_m]。
        设 A 为全批当前模态可解码的请求条目数。窗口下标 b、请求下标 c 各为 long [A]，
        b[:, None] 为 [A, 1]，rows[b,c] 为 [A, P_m]，取出的 states 为 [A, P_m, D_dec]。
        输出头给出 [A, P_m, U_m]；还原后 values [A, *S_m, 10]。对 1D/2D 平滑时，
        时间轴前移后为 [A, 10, *S_m]，frames 和卷积结果均为 [A*10, 1, *S_m]。
        还原时间轴后仍为 [A, *S_m, 10]，再分块写入 out [B, R_m, P_m, U_m]。
        输出是依 0D、1D、2D 顺序排列的归一化预测列表：
        [float [B, R_0, 10], float [B, R_1, 65, 10], float [B, R_2, 65, 65, 10]]。
        """
        states = self._query_states(cache,query)
        has_inputs = cache[1].any(-1)
        predictions = []
        for m,branch in enumerate(query["branches"]):
            rows = branch["rows"]
            active = (rows[...,0] >= 0) & has_inputs[:,None]
            b,c = torch.where(active)
            out = states.new_zeros((*rows.shape,POINTS[m]))
            if b.numel():
                values = unpatchify(self.heads[m](states[b[:,None],rows[b,c]]),m)
                if m:
                    frames = values.movedim(-1,1).flatten(0,1).unsqueeze(1)
                    frames = frames + self.smooth[m-1](frames)
                    values = frames.squeeze(1).unflatten(0,(-1,10)).movedim(1,-1)
                out[b,c] = patchify(values,m).to(out.dtype)
            predictions.append(unpatchify(out,m))
        return predictions

    def predict_risk(self, cache, query):
        """输入 cache = (kv: float [B, N, D_dec], 编码行有效位: bool [B, N])，每窗请求一行。
        query = {"ids": long [B, 1, 8], "geom": float [B, 1, 5], "mask": bool [B, 1]}。
        标准 DataLoader 还提供 "branches": 三个请求分支字典的列表（键值见 decode）；本方法只用前三键。
        解码状态 [B, 1, D_dec] 选出 q [B, D_dec]。Query 有效位和输入非空标记各 [B]，
        合成 valid: bool [B]。风险头输出 [B, 1]，压缩末维后经 sigmoid 得到概率 [B]。
        返回 float [B]，无有效请求或输入的位置为零。
        """
        if query["mask"].shape[1] != 1:
            raise ValueError("risk prediction requires a single query")
        q = self._query_states(cache,query)[:,0]
        valid = query["mask"][:,0] & cache[1].any(-1)
        return self.risk(q).squeeze(-1).sigmoid().masked_fill(~valid,0)

    def forward(self, batch):
        """执行编码、Query 解码和三路预测。DataLoader 返回以下嵌套字典。

        batch = {"inputs": inputs, "queries": query}。
        inputs = {
            "ids": long [B, N, 8]，输入 token 的八列元数据（列序见 Conditions.forward），
            "geom": float [B, N, 5]，每行五个几何分量，
            "mask": bool [B, N]，True 为有效编码行，
            "branches": [0D 分支字典, 1D 分支字典, 2D 分支字典]。
        }
        每个输入分支 = {
            "value": float [B, C_m, *S_m, 10]，输入网格，
            "valid": bool [B, C_m, *S_m, 10]，逐点可见位，
            "rows": long [B, C_m, P_m]，块对应的编码行号，-1 表示无有效行，
            "local_mask": bool [B, C_1, 16]（1D）或 [B, C_2, 192]（2D），0D 无此键。
        }
        query = {
            "ids": long [B, Q, 8]，Query 的八列元数据（列序见 Conditions.forward），
            "geom": float [B, Q, 5]，所请求块的几何分量，
            "mask": bool [B, Q]，True 为有效请求行，
            "branches": [0D 请求字典, 1D 请求字典, 2D 请求字典]。
        }
        每个请求分支 = {
            "rows": long [B, R_m, P_m]，请求块对应的 Query 行号，填充处为 -1，
            "value": float [B, R_m, *S_m, 10]，目标网格，
            "valid": bool [B, R_m, *S_m, 10]，目标逐点有效位，
            "score": bool [B, R_m, *S_m, 10]，要计分的位置，
            "weight": float [B, R_m, *S_m, 10]，逐点监督权重，
            "kind": long [B, R_m]，条目的损失类型编号。
        }

        输入侧逐点张量按模态展开为 [B, C_0, 10]、[B, C_1, 65, 10]、[B, C_2, 65, 65, 10]。
        请求侧逐点张量为 [B, R_0, 10]、[B, R_1, 65, 10]、[B, R_2, 65, 65, 10]。
        编码缓存为 (float [B, N, D_dec], bool [B, N])。训练时 p 遍历各形状的可学习参数，
        p.flatten() 为 [p.numel()]，其首元素和累加的 anchor 都是标量 []，广播加到第一个预测。
        输出是依 0D、1D、2D 顺序排列的归一化预测列表：
        [float [B, R_0, 10], float [B, R_1, 65, 10], float [B, R_2, 65, 65, 10]]。
        """
        predictions = self.decode(self.encode(batch["inputs"]),batch["queries"])
        if self.training and torch.is_grad_enabled():
            anchor = sum(p.flatten()[0]*0 for p in self.parameters() if p.requires_grad)
            predictions[0] = predictions[0] + anchor
        return predictions
