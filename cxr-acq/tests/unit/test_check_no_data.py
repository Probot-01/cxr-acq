import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("cnd", Path(__file__).parents[2] / "scripts" / "check_no_data.py")
cnd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnd)


def test_blocks_data_and_images():
    assert cnd.main(["data/raw/x.csv"]) == 1
    assert cnd.main(["notes/img.jpg"]) == 1
    assert cnd.main(["src/cxr/utils.py"]) == 0
