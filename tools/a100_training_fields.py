"""根据训练字段约定，从分片布局选取模型输入和监督字段。"""


EAST_EFIT_ONLY_FIELDS = frozenset({
    "QPSI", "FPOL", "PPRIME", "FFPRIM",
    "EFIT_MFILE:CCBRSP", "EFIT_MFILE:CMPR2", "EFIT_MFILE:CSILOP",
    "EFIT_MFILE:FWTMP2", "EFIT_MFILE:FWTSI", "EFIT_MFILE:SAIMPI",
    "EFIT_MFILE:SAISIL", "EFIT_MFILE:SILOPT",
})
EAST_REDUNDANT_BOUNDARY_FIELDS = frozenset({"R8", "Z8"})


def select_training_fields(layout):
    """在组窗、归一化和生成掩码前按布局筛选字段。"""
    if layout["device"] != "EAST":
        return list(layout["fields"])

    selected = []
    for field in layout["fields"]:
        archive, _, name = field["path"].rpartition("/")
        if name in EAST_REDUNDANT_BOUNDARY_FIELDS:
            continue
        if name in EAST_EFIT_ONLY_FIELDS and archive != "EFIT_lastest_data":
            continue
        selected.append(field)
    return selected
