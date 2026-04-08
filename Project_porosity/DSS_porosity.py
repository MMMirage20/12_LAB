from __future__ import annotations

import datetime as _dt
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QComboBox,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class Material:
    id: int
    name: str
    pore_area_mean: float
    pore_area_std: float
    porous_mean: float
    porous_std: float


class MaterialsRepository:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    @property
    def db_path(self) -> Path:
        return self._db_path

    def ensure_created_with_seed(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(str(self._db_path)) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS Materials (
                    ID INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
                    NAME TEXT NOT NULL,
                    PORE_AREA_MEAN REAL NOT NULL,
                    PORE_AREA_STD REAL NOT NULL,
                    POROUS_MEAN REAL NOT NULL,
                    POROUS_STD REAL NOT NULL
                )
                """
            )

            cur.execute("SELECT COUNT(*) FROM Materials")
            (count,) = cur.fetchone()
            if not count:
                rows = [
                    ("Газосиликат", 9.0, 0.8, 0.09, 0.05),
                    ("Материал2", 12.0, 5.0, 0.10, 0.01),
                    ("Материал3", 15.0, 8.0, 0.20, 0.05),
                    ("Материал4", 14.0, 7.0, 0.30, 0.07),
                ]
                cur.executemany(
                    """
                    INSERT INTO Materials(NAME, PORE_AREA_MEAN, PORE_AREA_STD, POROUS_MEAN, POROUS_STD)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )

            # Приводим к значениям из макета ЛР12 (задание 2).
            cur.execute(
                """
                UPDATE Materials
                SET PORE_AREA_MEAN = ?, PORE_AREA_STD = ?, POROUS_MEAN = ?, POROUS_STD = ?
                WHERE lower(NAME) IN ('газосиликат', 'газоселикат')
                """,
                (9.0, 0.8, 0.09, 0.05),
            )
            if cur.rowcount == 0:
                cur.execute(
                    """
                    INSERT INTO Materials(NAME, PORE_AREA_MEAN, PORE_AREA_STD, POROUS_MEAN, POROUS_STD)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ("Газосиликат", 9.0, 0.8, 0.09, 0.05),
                )

    def list_materials(self) -> list[Material]:
        with sqlite3.connect(str(self._db_path)) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT ID, NAME, PORE_AREA_MEAN, PORE_AREA_STD, POROUS_MEAN, POROUS_STD FROM Materials ORDER BY ID"
            )
            return [Material(*row) for row in cur.fetchall()]


def _bgr_to_qpixmap(image_bgr: np.ndarray) -> QPixmap:
    if image_bgr is None or image_bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


def _gray_to_qpixmap(image_gray: np.ndarray) -> QPixmap:
    if image_gray is None or image_gray.size == 0:
        return QPixmap()
    if len(image_gray.shape) != 2:
        raise ValueError("Expected grayscale image")
    h, w = image_gray.shape
    qimg = QImage(image_gray.data, w, h, w, QImage.Format_Grayscale8)
    return QPixmap.fromImage(qimg)


def _apply_enhancements_bgr(image_bgr: np.ndarray, contrast: float, brightness: float, sharpness: float) -> np.ndarray:
    """
    contrast/brightness/sharpness are typical PIL factors:
      1.0 - no change,
      <1.0 уменьшение,
      >1.0 увеличение.
    """
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    pil = ImageEnhance.Contrast(pil).enhance(contrast)
    pil = ImageEnhance.Brightness(pil).enhance(brightness)
    pil = ImageEnhance.Sharpness(pil).enhance(sharpness)
    rgb = np.asarray(pil)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class MainWindow(QMainWindow):
    def __init__(self, repo: MaterialsRepository) -> None:
        super().__init__()
        self._repo = repo
        self._materials: list[Material] = []
        self._selected_material: Optional[Material] = None

        self._image_path: Optional[Path] = None
        self._image_src: Optional[np.ndarray] = None
        self._image_for_analysis: Optional[np.ndarray] = None
        self._image_mask: Optional[np.ndarray] = None
        self._image_bad_only: Optional[np.ndarray] = None
        self._last_all_areas: list[float] = []
        self._last_porous: Optional[float] = None
        self._last_bad_count: Optional[int] = None
        self._norm_value_labels: dict[str, QLabel] = {}

        self.setWindowTitle("Quality porous material")
        self.resize(1180, 700)

        root = QWidget(self)
        self.setCentralWidget(root)
        layout = QGridLayout(root)
        layout.setColumnStretch(0, 2)
        layout.setColumnStretch(1, 2)
        layout.setColumnStretch(2, 1)
        layout.setRowStretch(0, 2)
        layout.setRowStretch(1, 2)

        # Images (layout close to sample screenshot)
        self.label_src = QLabel()
        self.label_src.setAlignment(Qt.AlignCenter)
        self.label_src.setMinimumSize(420, 320)
        self.label_src.setStyleSheet("border: 1px solid #999; background: #fff;")
        self.label_src.setText("Исходное изображение")

        self.label_mask = QLabel()
        self.label_mask.setAlignment(Qt.AlignCenter)
        self.label_mask.setMinimumSize(420, 320)
        self.label_mask.setStyleSheet("border: 1px solid #999; background: #fff;")
        self.label_mask.setText("Изображение для анализа")

        self.label_bad = QLabel()
        self.label_bad.setAlignment(Qt.AlignCenter)
        self.label_bad.setMinimumSize(420, 300)
        self.label_bad.setStyleSheet("border: 1px solid #999; background: #fff;")
        self.label_bad.setText("Аномальные поры")

        layout.addWidget(self.label_src, 0, 0, 1, 1)
        layout.addWidget(self.label_mask, 0, 1, 1, 1)
        layout.addWidget(self.label_bad, 1, 0, 1, 1)

        # Right: controls
        controls_box = QGroupBox("")
        controls_layout = QVBoxLayout(controls_box)

        top_buttons = QHBoxLayout()
        self.combo_material = QComboBox()
        self.combo_material.hide()
        self.combo_material.currentIndexChanged.connect(self._on_material_changed)

        self.btn_open = QPushButton("Open")
        self.btn_open.clicked.connect(self._open_image)
        top_buttons.addWidget(self.btn_open, 1)

        self.btn_webcam = QPushButton("Webcam")
        self.btn_webcam.setEnabled(False)
        top_buttons.addWidget(self.btn_webcam, 1)

        controls_layout.addLayout(top_buttons)

        # Sliders: contrast / brightness / sharpness (ЛР11 requirement, used in ЛР12)
        controls_layout.addWidget(QLabel("контрастность"))
        self.slider_contrast = QSlider(Qt.Horizontal)
        self.slider_contrast.setMinimum(0)
        self.slider_contrast.setMaximum(200)
        self.slider_contrast.setValue(100)
        self.slider_contrast.valueChanged.connect(self._maybe_reanalyze_live)
        controls_layout.addWidget(self.slider_contrast)

        controls_layout.addWidget(QLabel("яркость"))
        self.slider_brightness = QSlider(Qt.Horizontal)
        self.slider_brightness.setMinimum(0)
        self.slider_brightness.setMaximum(200)
        self.slider_brightness.setValue(100)
        self.slider_brightness.valueChanged.connect(self._maybe_reanalyze_live)
        controls_layout.addWidget(self.slider_brightness)

        controls_layout.addWidget(QLabel("резкость"))
        self.slider_sharpness = QSlider(Qt.Horizontal)
        self.slider_sharpness.setMinimum(0)
        self.slider_sharpness.setMaximum(300)
        self.slider_sharpness.setValue(100)
        self.slider_sharpness.valueChanged.connect(self._maybe_reanalyze_live)
        controls_layout.addWidget(self.slider_sharpness)

        # Доп. задание 3: sensitivity slider (HSV upper bound)
        controls_layout.addWidget(QLabel("Чувствительность поиска пор"))
        self.slider_sens = QSlider(Qt.Horizontal)
        self.slider_sens.setMinimum(50)
        self.slider_sens.setMaximum(200)
        self.slider_sens.setValue(120)
        self.slider_sens.valueChanged.connect(self._maybe_reanalyze_live)
        controls_layout.addWidget(self.slider_sens)

        extra_row = QHBoxLayout()
        self.btn_report = QPushButton("Сохранить в отчет")
        self.btn_report.clicked.connect(self._save_report)
        extra_row.addWidget(self.btn_report)

        self.btn_hist = QPushButton("Показать распределение")
        self.btn_hist.clicked.connect(self._show_hist)
        extra_row.addWidget(self.btn_hist)
        controls_layout.addLayout(extra_row)

        norms_box = QGroupBox("")
        norms_layout = QGridLayout(norms_box)
        norms_layout.setHorizontalSpacing(8)
        norms_layout.setVerticalSpacing(4)

        self.combo_material_norm = QComboBox()
        self.combo_material_norm.currentIndexChanged.connect(self._on_material_norm_changed)
        norms_layout.addWidget(self.combo_material_norm, 0, 0, 1, 2)

        self.btn_apply_material = QPushButton("Изменить")
        self.btn_apply_material.clicked.connect(self._apply_norm_material)
        norms_layout.addWidget(self.btn_apply_material, 1, 0, 1, 2)

        self._norm_value_labels["area"] = QLabel("-")
        self._norm_value_labels["area_std"] = QLabel("-")
        self._norm_value_labels["porous"] = QLabel("-")
        self._norm_value_labels["porous_std"] = QLabel("-")

        norms_layout.addWidget(QLabel("Площадь поры"), 0, 2)
        norms_layout.addWidget(self._norm_value_labels["area"], 1, 2)
        norms_layout.addWidget(QLabel("Откл."), 1, 3)
        norms_layout.addWidget(self._norm_value_labels["area_std"], 1, 4)
        norms_layout.addWidget(QLabel("Пористость"), 2, 2)
        norms_layout.addWidget(self._norm_value_labels["porous"], 3, 2)
        norms_layout.addWidget(QLabel("Откл."), 3, 3)
        norms_layout.addWidget(self._norm_value_labels["porous_std"], 3, 4)
        controls_layout.addWidget(norms_box)

        controls_layout.addWidget(QLabel("Отчет:"))
        self.text_report = QTextEdit()
        self.text_report.setReadOnly(True)
        self.text_report.setMinimumHeight(220)
        controls_layout.addWidget(self.text_report, 2)

        layout.addWidget(controls_box, 0, 2, 2, 1)

        self._load_materials()

    def _load_materials(self) -> None:
        self._materials = self._repo.list_materials()
        self.combo_material.blockSignals(True)
        self.combo_material_norm.blockSignals(True)
        self.combo_material.clear()
        self.combo_material_norm.clear()
        for m in self._materials:
            self.combo_material.addItem(f"{m.id}. {m.name}", userData=m.id)
            self.combo_material_norm.addItem(m.name, userData=m.id)
        self.combo_material.blockSignals(False)
        self.combo_material_norm.blockSignals(False)
        if self._materials:
            self.combo_material.setCurrentIndex(0)
            self.combo_material_norm.setCurrentIndex(0)
            self._set_material(self._materials[0])

    def _set_material(self, m: Material) -> None:
        self._selected_material = m
        self._norm_value_labels["area"].setText(f"{m.pore_area_mean:g}")
        self._norm_value_labels["area_std"].setText(f"{m.pore_area_std:g}")
        self._norm_value_labels["porous"].setText(f"{m.porous_mean:g}")
        self._norm_value_labels["porous_std"].setText(f"{m.porous_std:g}")

    def _on_material_changed(self) -> None:
        idx = self.combo_material.currentIndex()
        if idx < 0 or idx >= len(self._materials):
            self._selected_material = None
            return
        self.combo_material_norm.blockSignals(True)
        self.combo_material_norm.setCurrentIndex(idx)
        self.combo_material_norm.blockSignals(False)
        self._set_material(self._materials[idx])
        self._maybe_reanalyze_live()

    def _on_material_norm_changed(self) -> None:
        idx = self.combo_material_norm.currentIndex()
        if idx < 0 or idx >= len(self._materials):
            return
        self.combo_material.blockSignals(True)
        self.combo_material.setCurrentIndex(idx)
        self.combo_material.blockSignals(False)
        self._set_material(self._materials[idx])

    def _apply_norm_material(self) -> None:
        idx = self.combo_material_norm.currentIndex()
        if idx < 0 or idx >= len(self._materials):
            return
        self.combo_material.setCurrentIndex(idx)
        self._maybe_reanalyze_live()

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Открыть изображение",
            str(Path.cwd()),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*.*)",
        )
        if not path:
            return
        self._image_path = Path(path)
        img = cv2.imread(str(self._image_path), cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "Ошибка", "Не удалось прочитать изображение.")
            return
        self._image_src = img
        self._image_for_analysis = None
        self._image_mask = None
        self._image_bad_only = None
        self._last_all_areas = []
        self._last_porous = None
        self._last_bad_count = None
        self.label_src.setPixmap(_bgr_to_qpixmap(img).scaled(self.label_src.size(), Qt.KeepAspectRatio))
        self.label_mask.setText("Изображение для анализа")
        self.label_bad.setText("Аномальные поры")
        self.text_report.clear()

    def _maybe_reanalyze_live(self) -> None:
        if self._image_src is None or self._selected_material is None:
            return
        # “в реальном времени” — пересчитываем результат при изменении порога
        self._analyze()

    def _analyze(self) -> None:
        if self._image_src is None:
            QMessageBox.information(self, "Нет изображения", "Сначала откройте изображение.")
            return
        if self._selected_material is None:
            QMessageBox.information(self, "Нет материала", "Сначала выберите материал.")
            return

        contrast = max(0.0, float(self.slider_contrast.value()) / 100.0)
        brightness = max(0.0, float(self.slider_brightness.value()) / 100.0)
        sharpness = max(0.0, float(self.slider_sharpness.value()) / 100.0)
        enhanced = _apply_enhancements_bgr(self._image_src, contrast=contrast, brightness=brightness, sharpness=sharpness)
        self._image_for_analysis = enhanced

        overlay, porous, bad_cnt, all_areas, mask_gray, bad_only = self.explore(
            image=enhanced,
            upper_threshold=int(self.slider_sens.value()),
            mat_area=self._selected_material.pore_area_mean,
            mat_area_std=self._selected_material.pore_area_std,
        )
        self._image_mask = mask_gray
        self._image_bad_only = bad_only
        self._last_porous = porous
        self._last_bad_count = bad_cnt
        self._last_all_areas = all_areas

        self.label_mask.setPixmap(
            _gray_to_qpixmap(mask_gray).scaled(self.label_mask.size(), Qt.KeepAspectRatio)
        )
        self.label_bad.setPixmap(
            _bgr_to_qpixmap(bad_only).scaled(self.label_bad.size(), Qt.KeepAspectRatio)
        )
        self.text_report.setPlainText(self._format_report_text())

    def _format_report_text(self) -> str:
        m = self._selected_material
        if m is None or self._last_porous is None or self._last_bad_count is None:
            return ""
        porous = self._last_porous
        in_norm = (m.porous_mean - m.porous_std) <= porous <= (m.porous_mean + m.porous_std)
        status = "пористость в норме" if in_norm else "превышена"
        return (
            f"Материал: {m.name}\n"
            f"Чувствительность (HSV upper): {self.slider_sens.value()}\n"
            f"Пористость: {porous:.6f}\n"
            f"Статус: {status}\n"
            f"Аномальных пор: {self._last_bad_count}\n"
            f"Всего пор (контуров): {len(self._last_all_areas)}\n"
        )

    # ===== ЛР12 (и доп. задания) =====
    @staticmethod
    def explore(
        image: np.ndarray,
        upper_threshold: int,
        mat_area: float,
        mat_area_std: float,
    ) -> tuple[np.ndarray, float, int, list[float], np.ndarray, np.ndarray]:
        """
        Вход:
          image: BGR изображение (OpenCV)
          upper_threshold: параметр чувствительности (50..200)
          mat_area/mat_area_std: норма площади поры (из БД)
        Выход:
          overlay_image: изображение с контурами пор
          porous: пористость (отношение площади всех пор к площади изображения)
          bad_count: число "плохих" пор
          all_areas: площади всех найденных пор (для гистограммы)
          mask_gray: бинарная маска пор (для окна "изображение для анализа")
          bad_only_bgr: изображение, где оставлены только "плохие" поры
        """
        image = np.copy(image)

        # дополнительная обработка шумов
        blured = cv2.GaussianBlur(image, (5, 5), 0)

        # конвертация BGR -> HSV
        hsv = cv2.cvtColor(blured, cv2.COLOR_BGR2HSV)
        lower_black = np.array([0, 0, 0], dtype=np.uint8)
        slider_val = int(np.clip(upper_threshold, 0, 255))
        upper_black = np.array([slider_val, slider_val, slider_val], dtype=np.uint8)

        # маска для обнаружения контуров пор
        mask = cv2.inRange(hsv, lower_black, upper_black)
        mask_gray = mask

        # OpenCV 3/4 compatibility
        contours_info = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if len(contours_info) == 3:
            _, contours, _ = contours_info
        else:
            contours, _ = contours_info

        good_contours: list[np.ndarray] = []
        bad_contours: list[np.ndarray] = []
        all_areas: list[float] = []

        area_sum = 0.0
        for contour in contours:
            a = float(cv2.contourArea(contour))
            all_areas.append(a)
            area_sum += a
            if (mat_area - mat_area_std) <= a <= (mat_area + mat_area_std):
                good_contours.append(contour)
            else:
                bad_contours.append(contour)

        porous = area_sum / float(image.shape[0] * image.shape[1])

        overlay = np.copy(image)
        # 'хорошие' поры зеленым, 'плохие' красным (BGR)
        cv2.drawContours(overlay, good_contours, -1, (0, 255, 0), 2)
        cv2.drawContours(overlay, bad_contours, -1, (0, 0, 255), 2)

        # “только плохие поры” — как на примере (красные области)
        bad_only = np.full_like(image, 255)
        cv2.drawContours(bad_only, bad_contours, -1, (0, 0, 255), -1)

        return overlay, porous, len(bad_contours), all_areas, mask_gray, bad_only

    def _save_report(self) -> None:
        if self._selected_material is None or self._last_porous is None or self._last_bad_count is None:
            QMessageBox.information(self, "Нет данных", "Сначала выполните анализ изображения.")
            return
        if self._image_bad_only is None:
            QMessageBox.information(self, "Нет результата", "Сначала выполните анализ изображения.")
            return

        out_dir = Path.cwd() / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

        report_path = out_dir / f"report_{stamp}.txt"
        image_path = out_dir / f"result_{stamp}.png"

        report_path.write_text(self._format_report_text(), encoding="utf-8")
        cv2.imwrite(str(image_path), self._image_bad_only)

        QMessageBox.information(self, "Готово", f"Сохранено:\n{report_path}\n{image_path}")

    def _show_hist(self) -> None:
        if not self._last_all_areas:
            QMessageBox.information(self, "Нет данных", "Сначала выполните анализ изображения.")
            return
        plt.figure("Распределение площадей пор")
        plt.hist(self._last_all_areas, bins=20)
        plt.xlabel("Площадь поры (пиксели^2)")
        plt.ylabel("Частота")
        plt.grid(True, alpha=0.3)
        plt.show()


def main() -> None:
    repo = MaterialsRepository(Path.cwd() / "Project_porosity" / "materials.db")
    repo.ensure_created_with_seed()

    app = QApplication([])
    w = MainWindow(repo)
    w.show()
    app.exec_()


if __name__ == "__main__":
    main()

