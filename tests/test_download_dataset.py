from pathlib import Path

from download_dataset import collect_realwaste_records


def test_realwaste_import_maps_only_supported_classes(tmp_path: Path):
    (tmp_path / "Cardboard").mkdir()
    (tmp_path / "Miscellaneous Trash").mkdir()
    (tmp_path / "Food Organics").mkdir()
    (tmp_path / "Cardboard" / "sample.jpg").touch()
    (tmp_path / "Miscellaneous Trash" / "sample.jpg").touch()
    (tmp_path / "Food Organics" / "sample.jpg").touch()
    (tmp_path / "Plastic_1.jpg").touch()

    records = collect_realwaste_records(tmp_path)

    assert [path.name for path in records["cardboard"]] == ["sample.jpg"]
    assert [path.name for path in records["trash"]] == ["sample.jpg"]
    assert [path.name for path in records["plastic"]] == ["Plastic_1.jpg"]
    assert not records["paper"]

