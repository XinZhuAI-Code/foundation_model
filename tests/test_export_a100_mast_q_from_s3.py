import io
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import export_a100_mast_q_from_s3 as exporter


def _json(value):
    return json.dumps(value).encode()


def _objects(shot, *, recorded_shot=None):
    prefix = f"{exporter.OBJECT_ROOT}/{shot}.zarr/efm"
    objects = {}
    q = np.array([[1, 2, 3], [4, 5, 6]], dtype="<f4")
    arrays = {
        "qpsi_c": (q, {"uda_name": "EFM_Q(PSI)_(C)", "shot_id": recorded_shot or shot,
                       "_ARRAY_DIMENSIONS": ["normalizedpsi", "time_alt"]}),
        "normalizedpsi": (np.array([0, 1], dtype="<f4"), {}),
        "time_alt": (np.array([25, 30, 35], dtype="<f4"), {"units": "ms"}),
    }
    for name, (values, attrs) in arrays.items():
        array = f"{prefix}/{name}"
        objects[f"{array}/.zarray"] = _json({"zarr_format": 2, "shape": values.shape, "chunks": values.shape,
                                            "dtype": values.dtype.str, "fill_value": None, "compressor": None,
                                            "filters": None, "order": "F"})
        objects[f"{array}/.zattrs"] = _json(attrs)
        objects[f"{array}/" + ".".join("0" for _ in values.shape)] = values.tobytes(order="F")
    return objects


class Response(io.BytesIO):
    def __init__(self, status, body=b"", headers=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class MockHTTPS:
    def __init__(self, objects):
        self.objects = objects
        self.requests = []
        self.connections = []

    def __call__(self, host, *, timeout):
        assert host == exporter.HOST and timeout > 0
        owner = self

        class Connection:
            closed = False

            def request(self, method, path, headers):
                assert method == "GET" and not self.closed and headers["Accept-Encoding"] == "identity"
                self.path = path
                owner.requests.append(path)

            def getresponse(self):
                fixture = owner.objects.get(self.path)
                if isinstance(fixture, list):
                    fixture = fixture.pop(0)
                if isinstance(fixture, Exception):
                    raise fixture
                if isinstance(fixture, tuple):
                    return Response(*fixture)
                return Response(404) if fixture is None else Response(200, fixture)

            def close(self):
                self.closed = True

        connection = Connection()
        self.connections.append(connection)
        return connection


class ExportTests(unittest.TestCase):
    def test_exact_objects_native_data_and_persistent_connection(self):
        transport = MockHTTPS({**_objects("101"), **_objects("102")})
        with TemporaryDirectory() as directory, patch.object(exporter, "HTTPSConnection", transport):
            root = Path(directory)
            census = root / "shots.txt"
            raw = b"MAST:101\r\nEAST:103\r\nMAST:102\r\n"
            census.write_bytes(raw)
            output = root / "q"
            report = exporter.run(census, output, workers=1)
            self.assertEqual(report["state"], "published")
            self.assertEqual(report["summary"]["shot_list_sha256"], sha256(raw).hexdigest())
            self.assertEqual(report["summary"]["exported"], 2)
            self.assertEqual(set(transport.requests), set(transport.objects))
            self.assertEqual(len(transport.requests), 18)
            self.assertEqual(len(transport.connections), 1)
            self.assertTrue(transport.connections[0].closed)
            with np.load(output / "101.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["q"], [[1, 4], [2, 5], [3, 6]])
                np.testing.assert_array_equal(data["psi_norm"], [0, 1])
                np.testing.assert_allclose(data["time"], [.025, .03, .035])
            provenance = json.loads((output / "provenance.json").read_bytes())["101"]
            self.assertEqual(provenance["source_time_path"], "efm/time_alt")
            self.assertEqual(provenance["source_radial_axis"], "efm/normalizedpsi")
            self.assertEqual(provenance["source_time_unit"], "ms")
            self.assertEqual(len(provenance["source_objects"]), 9)
            self.assertEqual(exporter.run(census, output, workers=1)["summary"], report["summary"])
            self.assertEqual(len(transport.requests), 18)

    def test_transient_errors_prevent_seal_and_resume_committed_shots(self):
        first, second = _objects("101"), _objects("102")
        key = f"{exporter.OBJECT_ROOT}/102.zarr/efm/qpsi_c/.zarray"
        second[key] = [(503, b"SlowDown"), TimeoutError("temporary"), second[key]]
        transport = MockHTTPS({**first, **second, **_objects("104", recorded_shot="999")})
        with TemporaryDirectory() as directory, patch.object(exporter, "HTTPSConnection", transport), patch.object(exporter, "sleep"):
            root = Path(directory)
            census = root / "shots.txt"
            census.write_bytes(b"MAST:101\nMAST:102\nMAST:103\nMAST:104\n")
            output = root / "q"
            report = exporter.run(census, output, workers=1, retries=1)
            self.assertEqual(report["pending"], 1)
            self.assertFalse(output.exists())
            work = Path(report["work"])
            self.assertTrue((work / "unresolved" / "102.json").is_file())
            self.assertFalse((work / "shots" / "102").exists())
            self.assertEqual(transport.requests.count(key), 2)
            self.assertEqual(transport.requests.count(f"{exporter.OBJECT_ROOT}/103.zarr/efm/qpsi_c/.zarray"), 1)
            report = exporter.run(census, output, workers=1, retries=1)
            self.assertEqual(report["state"], "published")
            self.assertEqual(report["summary"]["rejection_counts"], {"confirmed_404": 1, "invalid_source": 1})
            rejected = json.loads((output / "rejected.json").read_bytes())
            self.assertTrue(rejected["103"][0].startswith("confirmed_404:"))
            self.assertTrue(rejected["104"][0].startswith("invalid_source:"))
            self.assertFalse((work / "unresolved" / "102.json").exists())
            self.assertTrue(all(transport.requests.count(path) == 1 for path in first))

    def test_forbidden_is_not_retried_or_reported_as_absent(self):
        path = f"{exporter.OBJECT_ROOT}/101.zarr/efm/qpsi_c/.zarray"
        transport = MockHTTPS({path: (403, b"AccessDenied")})
        with patch.object(exporter, "HTTPSConnection", transport), patch.object(exporter, "sleep") as delay:
            _, signal, status, message = exporter._read("101", exporter.OfficialS3(3, 3))
        self.assertIsNone(signal)
        self.assertEqual(status, "access_error")
        self.assertIn("403", message)
        self.assertEqual(transport.requests, [path])
        delay.assert_not_called()

    def test_subset_seal_and_bounded_attempts(self):
        transport = MockHTTPS(_objects("102"))
        with TemporaryDirectory() as directory, patch.object(exporter, "HTTPSConnection", transport):
            root = Path(directory)
            census = root / "shots.txt"
            raw = b"MAST:101\r\nMAST:102\r\nMAST:103\r\n"
            census.write_bytes(raw)
            output = root / "subset"
            first = exporter.run(census, output, offset=1, limit=2, max_new=1, workers=1)
            self.assertEqual(first["pending"], 1)
            self.assertFalse(output.exists())
            final = exporter.run(census, output, offset=1, limit=2, workers=1)["summary"]
            self.assertEqual(final["scope"], "subset")
            self.assertEqual(final["input_shot_list_sha256"], sha256(raw).hexdigest())
            expected = sha256(b"MAST:102\nMAST:103\n").hexdigest()
            self.assertEqual(final["shot_list_sha256"], expected)
            self.assertEqual(final["selected_ids_sha256"], expected)
            self.assertFalse(any("101.zarr" in path for path in transport.requests))


if __name__ == "__main__":
    unittest.main()
