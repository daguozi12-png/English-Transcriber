import json
import os
import sys
import traceback
import subprocess
import numpy as np
import sounddevice as sd
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QPlainTextEdit,
    QTextEdit,
    QLabel,
    QHBoxLayout,
    QPushButton,
    QMessageBox,
    QComboBox,
    QProgressBar,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QTextCursor


def _script_dir():
    return os.path.dirname(os.path.abspath(__file__))


def _excepthook(etype, value, tb):
    """Show uncaught exceptions in a message box so the app doesn't just close."""
    text = "".join(traceback.format_exception(etype, value, tb))
    if QApplication.instance() is not None:
        QMessageBox.critical(None, "Error", f"An error occurred:\n\n{text[:2000]}")
    else:
        print(text, file=sys.stderr)
    sys.__excepthook__(etype, value, tb)


sys.excepthook = _excepthook


def get_input_devices():
    """Return list of (index, name) for all audio input devices."""
    devices = []
    try:
        all_devs = sd.query_devices()
        for i, dev in enumerate(all_devs):
            if dev.get("max_input_channels", 0) > 0:
                name = dev.get("name", f"Device {i}")
                devices.append((i, name))
    except Exception:
        pass
    return devices


class LevelMeterThread(QThread):
    """When idle, reads from selected mic and emits level for the bar."""

    level_update = pyqtSignal(float)

    def __init__(self, device_index=None):
        super().__init__()
        self._device_index = device_index
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        try:
            block_size = 512
            with sd.InputStream(
                device=self._device_index,
                channels=1,
                dtype=np.float32,
                blocksize=block_size,
                samplerate=16000,
            ) as stream:
                while self._running:
                    block, _ = stream.read(block_size)
                    if block is None or not self._running:
                        break
                    rms = float(np.sqrt(np.mean(block ** 2)))
                    level = min(1.0, rms * 12)
                    self.level_update.emit(level)
        except Exception:
            pass


class WorkerProcessReader(QThread):
    """Runs the transcription worker in a separate process and reads its stdout."""

    segment_ready = pyqtSignal(str, str)
    error_occurred = pyqtSignal(str)
    status_update = pyqtSignal(str)
    process_finished = pyqtSignal(int)  # exit code
    level_update = pyqtSignal(float)  # 0.0 - 1.0
    english_only = pyqtSignal(str)  # transcription from Whisper before translation

    def __init__(self, input_device_index: int = None):
        super().__init__()
        self._input_device_index = input_device_index
        self._process = None

    def stop(self):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()

    def run(self):
        script_dir = _script_dir()
        worker_script = os.path.join(script_dir, "transcriber_worker.py")
        env = os.environ.copy()
        if self._input_device_index is not None:
            env["AUDIO_INPUT_DEVICE"] = str(self._input_device_index)
        try:
            self._process = subprocess.Popen(
                [sys.executable, worker_script],
                cwd=script_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as e:
            self.error_occurred.emit(f"Failed to start worker: {e}\n{traceback.format_exc()}")
            self.process_finished.emit(-1)
            return
        for line in iter(self._process.stdout.readline, ""):
            line = (line or "").strip()
            if not line:
                continue
            if line.startswith("STATUS:"):
                self.status_update.emit(line[7:].strip())
            elif line.startswith("LOG:"):
                print(line[4:], file=sys.stderr, flush=True)
            elif line.startswith("ERROR:"):
                self.error_occurred.emit(line[6:].strip())
            elif line.startswith("LEVEL:"):
                try:
                    level = float(line[6:].strip())
                    self.level_update.emit(min(1.0, max(0.0, level)))
                except ValueError:
                    pass
            elif line.startswith("ENGLISH:"):
                self.english_only.emit(line[8:].strip())
            elif line.startswith("SEGMENT:"):
                try:
                    data = json.loads(line[8:])
                    self.segment_ready.emit(
                        data.get("en", ""),
                        data.get("ar", ""),
                    )
                except Exception as e:
                    self.error_occurred.emit(f"Parse SEGMENT: {e}")
        self._process.wait()
        self.process_finished.emit(self._process.returncode or 0)


class FloatingTranscriberWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Live Transcription → Arabic")
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setStyleSheet(
            """
            QMainWindow { background-color: #000000; }
            QWidget#central { background-color: #ffffff; border: 3px solid #000000; }
            QWidget { background-color: #ffffff; font-size: 26px; }
            QPlainTextEdit, QTextEdit {
                background-color: #ffffff;
                color: #000000;
                border: none;
                border-radius: 6px;
                padding: 18px;
                font-size: 48px;
            }
            QLabel { color: #9ca3af; font-size: 24px; }
            QPushButton {
                background-color: #ffffff;
                color: #9ca3af;
                border: 1px solid #cccccc;
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 20px;
                min-width: 90px;
            }
            QPushButton:hover { background-color: #f0f0f0; }
            QPushButton:pressed { background-color: #e0e0e0; }
            QComboBox {
                background-color: #ffffff;
                color: #9ca3af;
                border: 1px solid #cccccc;
                border-radius: 6px;
                padding: 6px 12px;
                font-size: 22px;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #9ca3af;
            }
            QProgressBar {
                border: 1px solid #cccccc;
                border-radius: 6px;
                text-align: center;
                background-color: #f0f0f0;
                color: #9ca3af;
            }
            QProgressBar::chunk {
                background-color: #333333;
                border-radius: 5px;
            }
            """
        )
        self.setMinimumSize(560, 600)
        self.resize(860, 900)
        self._worker = None
        self._level_meter = None

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(6)
        layout.setContentsMargins(12, 12, 12, 12)

        title_bar = QHBoxLayout()
        title_label = QLabel("Live Transcription → Arabic")
        title_label.setMinimumWidth(0)
        title_bar.addWidget(title_label, 1)
        close_btn = QPushButton("Close")
        close_btn.setFixedWidth(110)
        close_btn.setMinimumWidth(110)
        close_btn.clicked.connect(self.close)
        title_bar.addWidget(close_btn, 0, Qt.AlignRight)
        layout.addLayout(title_bar)

        mic_layout = QHBoxLayout()
        mic_layout.addWidget(QLabel("Microphone:"))
        self._mic_combo = QComboBox()
        self._mic_combo.setMinimumHeight(36)
        input_devices = get_input_devices()
        default_input_idx = None
        try:
            default_input_idx = sd.default.device[0]
        except Exception:
            pass
        for i, (idx, name) in enumerate(input_devices):
            self._mic_combo.addItem(f"{name} ({idx})", idx)
            if default_input_idx is not None and idx == default_input_idx:
                self._mic_combo.setCurrentIndex(i)
        self._mic_combo.currentIndexChanged.connect(self._on_mic_changed)
        mic_layout.addWidget(self._mic_combo, 1)
        layout.addLayout(mic_layout)

        level_layout = QHBoxLayout()
        level_layout.addWidget(QLabel("Audio level:"))
        self._level_bar = QProgressBar()
        self._level_bar.setMinimum(0)
        self._level_bar.setMaximum(100)
        self._level_bar.setValue(0)
        self._level_bar.setMinimumHeight(28)
        level_layout.addWidget(self._level_bar, 1)
        layout.addLayout(level_layout)

        self._status_label = QLabel("Status: Click 'Start listening' to begin.")
        self._status_label.setStyleSheet("color: #9ca3af; font-weight: bold; font-size: 24px;")
        layout.addWidget(self._status_label)

        self._start_btn = QPushButton("Start listening")
        self._start_btn.setMinimumHeight(48)
        self._start_btn.clicked.connect(self.start_transcription)
        layout.addWidget(self._start_btn)
        hint = QLabel("If the app closes when you click Start, run from Command Prompt to see the error.")
        hint.setStyleSheet("color: #9ca3af; font-size: 18px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._text_en = QPlainTextEdit()
        self._text_en.setPlaceholderText("English transcription will appear here...")
        self._text_en.setMinimumHeight(340)
        layout.addWidget(self._text_en)

        self._text_ar = QTextEdit()
        self._text_ar.setPlaceholderText("الترجمة العربية ستظهر هنا...")
        self._text_ar.setMinimumHeight(340)
        self._text_ar.setLayoutDirection(Qt.RightToLeft)
        layout.addWidget(self._text_ar)

        self._start_level_meter()

    def _on_mic_changed(self):
        if self._worker is None:
            self._start_level_meter()

    def _start_level_meter(self):
        if self._worker is not None:
            return
        self._stop_level_meter()
        device_index = self._mic_combo.currentData()
        self._level_meter = LevelMeterThread(device_index=device_index)
        self._level_meter.level_update.connect(self._on_level)
        self._level_meter.start()

    def _stop_level_meter(self):
        if self._level_meter is not None:
            self._level_meter.stop()
            self._level_meter.wait(500)
            self._level_meter = None

    def _on_level(self, value: float):
        self._level_bar.setValue(int(value * 100))

    def start_transcription(self):
        if self._worker is not None:
            return
        self._start_btn.setEnabled(False)
        self._stop_level_meter()
        device_index = self._mic_combo.currentData()
        if device_index is not None:
            print(f"Using microphone: {self._mic_combo.currentText()}", flush=True)
        self._status_label.setText("Status: Starting...")
        self._worker = WorkerProcessReader(input_device_index=device_index)
        self._worker.segment_ready.connect(self._on_segment)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.status_update.connect(self._on_status)
        self._worker.level_update.connect(self._on_level)
        self._worker.english_only.connect(self._on_english_only)
        self._worker.process_finished.connect(self._on_process_finished)
        self._worker.start()

    def _on_process_finished(self, exit_code: int):
        if exit_code != 0:
            self._status_label.setText(
                f"Status: Engine stopped unexpectedly (code {exit_code}). "
                "You can click Start again, or run from Command Prompt to see the error."
            )
            self._start_btn.setEnabled(True)
            self._worker = None
        else:
            self._status_label.setText("Status: Stopped.")
            self._start_btn.setEnabled(True)
            self._worker = None
        self._start_level_meter()

    def _scroll_to_bottom(self, editor):
        """Scroll so the last line is fully visible (deferred so layout is updated)."""
        def do_scroll():
            cursor = editor.textCursor()
            cursor.movePosition(QTextCursor.End)
            editor.setTextCursor(cursor)
            editor.ensureCursorVisible()
            bar = editor.verticalScrollBar()
            bar.setValue(bar.maximum())
            # Run again after a short delay so the last line is fully in view
            QTimer.singleShot(50, lambda: (bar.setValue(bar.maximum()), editor.ensureCursorVisible()))
        QTimer.singleShot(0, do_scroll)

    def _on_english_only(self, text: str):
        if text:
            self._text_en.appendPlainText(text)
            self._scroll_to_bottom(self._text_en)

    def _on_segment(self, english: str, arabic: str):
        # English was already added via english_only when Whisper returned; only add Arabic here
        if arabic:
            self._text_ar.append(arabic)
            self._scroll_to_bottom(self._text_ar)

    def _on_status(self, msg: str):
        self._status_label.setText(f"Status: {msg}")

    def _on_error(self, msg: str):
        self._text_en.appendPlainText(f"[Error] {msg}")
        self._scroll_to_bottom(self._text_en)
        self._status_label.setText("Status: Error")

    def closeEvent(self, event):
        self._stop_level_meter()
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(3000)
        event.accept()


def main():
    try:
        print("Available audio input devices:", flush=True)
        for idx, name in get_input_devices():
            print(f"  [{idx}] {name}", flush=True)
        try:
            default_idx = sd.default.device[0]
            default_name = sd.query_devices(default_idx).get("name", "?")
            print(f"Default microphone: [{default_idx}] {default_name}", flush=True)
        except Exception:
            print("Default microphone: (system default)", flush=True)
        app = QApplication(sys.argv)
        app.setApplicationName("Live Transcriber")
        win = FloatingTranscriberWindow()
        win.show()
        sys.exit(app.exec_())
    except Exception as e:
        text = traceback.format_exc()
        try:
            app = QApplication.instance() or QApplication(sys.argv)
            QMessageBox.critical(None, "Startup error", f"An error occurred:\n\n{text[:2500]}")
        except Exception:
            print(text, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
