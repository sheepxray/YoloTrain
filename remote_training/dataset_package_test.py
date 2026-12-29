#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""标注站导出包（无 data.yaml）在训练节点自动切分并生成 data.yaml 的回归测试。"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from remote_training.worker import RemoteCallError, prepare_data_yaml  # noqa: E402


def test_flat_annotation_package():
    with tempfile.TemporaryDirectory(prefix="yolo-annotations-flat-") as td:
        d = Path(td)
        (d / "images").mkdir()
        (d / "labels").mkdir()
        for index, class_id in enumerate((0, 1, 0, 1, 0)):
            (d / "images" / f"img{index}.jpg").write_bytes(b"image")
            (d / "labels" / f"img{index}.txt").write_text(
                f"{class_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
        (d / "classes.json").write_text(
            json.dumps({"classes": ["cat", "dog"]}, ensure_ascii=False), encoding="utf-8"
        )
        (d / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
        (d / "README.txt").write_text("annotation export", encoding="utf-8")
        yaml_path = prepare_data_yaml(d, val_ratio=0.2)
        text = yaml_path.read_text(encoding="utf-8")
        assert "train: images/train" in text and "val: images/val" in text
        assert "0: 'cat'" in text and "1: 'dog'" in text
        train_images = sorted((d / "images" / "train").glob("*.jpg"))
        val_images = sorted((d / "images" / "val").glob("*.jpg"))
        assert len(train_images) == 4 and len(val_images) == 1
        for image in train_images:
            assert (d / "labels" / "train" / (image.stem + ".txt")).is_file()
        for image in val_images:
            assert (d / "labels" / "val" / (image.stem + ".txt")).is_file()


def test_existing_yaml_is_rewritten():
    with tempfile.TemporaryDirectory(prefix="yolo-existing-yaml-") as td:
        d = Path(td)
        (d / "data.yaml").write_text(
            "path: C:/other/station/data\ntrain: images/train\nval: images/val\nnames: ['x']\n",
            encoding="utf-8",
        )
        yaml_path = prepare_data_yaml(d)
        text = yaml_path.read_text(encoding="utf-8")
        assert "path: " + d.resolve().as_posix() in text
        assert "C:/other/station/data" not in text


def test_split_layout_without_yaml():
    with tempfile.TemporaryDirectory(prefix="yolo-split-layout-") as td:
        d = Path(td)
        for part in ("train", "val"):
            (d / "images" / part).mkdir(parents=True)
            (d / "labels" / part).mkdir(parents=True)
            (d / "images" / part / f"{part}.png").write_bytes(b"image")
            (d / "labels" / part / f"{part}.txt").write_text(
                f"{0 if part == 'train' else 1} 0.5 0.5 0.1 0.1\n", encoding="utf-8"
            )
        (d / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
        text = prepare_data_yaml(d).read_text(encoding="utf-8")
        assert "train: images/train" in text and "val: images/val" in text
        assert "0: 'cat'" in text and "1: 'dog'" in text


def test_invalid_packages_fail_clearly():
    with tempfile.TemporaryDirectory(prefix="yolo-bad-package-") as td:
        d = Path(td)
        (d / "images").mkdir()
        (d / "labels").mkdir()
        (d / "images" / "only.jpg").write_bytes(b"image")
        (d / "labels" / "only.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        try:
            prepare_data_yaml(d)
            raise AssertionError("单张图片应拒绝自动切分")
        except RemoteCallError as exc:
            assert "至少需要 2 张" in str(exc)
        (d / "classes.json").write_text(
            json.dumps({"classes": ["cat", "dog"]}), encoding="utf-8"
        )
        (d / "images" / "two.jpg").write_bytes(b"image")
        (d / "labels" / "two.txt").write_text("3 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        try:
            prepare_data_yaml(d)
            raise AssertionError("类别数量不足应报错")
        except RemoteCallError as exc:
            assert "超出 classes 定义" in str(exc)


if __name__ == "__main__":
    test_flat_annotation_package()
    test_existing_yaml_is_rewritten()
    test_split_layout_without_yaml()
    test_invalid_packages_fail_clearly()
    print("dataset_package_test: OK")
