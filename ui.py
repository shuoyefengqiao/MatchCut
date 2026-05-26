import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QTextEdit,
                             QListWidget, QSlider, QProgressBar, QFileDialog,
                             QMessageBox, QGroupBox, QComboBox, QSpinBox,
                             QDoubleSpinBox, QCheckBox, QTabWidget)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QPixmap, QFont
import cv2
from core.frame_matcher_system import FrameMatchingSystem


class ProcessingThread(QThread):
    progress_updated = pyqtSignal(int)
    message_updated = pyqtSignal(str)
    finished_processing = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, system, video1_path, video2_path, output_path, config):
        super().__init__()
        self.system = system
        self.video1_path = video1_path
        self.video2_path = video2_path
        self.output_path = output_path
        self.config = config

    def run(self):
        try:
            self.message_updated.emit("开始处理视频...")

            # 提取特征
            self.message_updated.emit("提取视频1特征...")
            embeddings1 = self.system.extract_embeddings(self.video1_path)
            self.progress_updated.emit(25)

            self.message_updated.emit("提取视频2特征...")
            embeddings2 = self.system.extract_embeddings(self.video2_path)
            self.progress_updated.emit(50)

            # 寻找匹配点
            self.message_updated.emit("寻找最佳剪辑点...")
            cuts = self.system.find_matching_cuts(self.video1_path, self.video2_path,
                                                  embeddings1, embeddings2)
            self.progress_updated.emit(75)

            # 生成最终视频
            self.message_updated.emit("生成最终视频...")
            self.system.create_final_video(self.video1_path, self.video2_path,
                                           cuts, self.output_path)
            self.progress_updated.emit(100)

            self.message_updated.emit("处理完成！")
            self.finished_processing.emit(self.output_path)

        except Exception as e:
            self.error_occurred.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.system = FrameMatchingSystem()
        self.current_video1 = None
        self.current_video2 = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("智能帧匹配自动剪辑系统")
        self.setGeometry(100, 100, 1200, 800)

        # 设置字体
        font = QFont()
        font.setPointSize(10)
        self.setFont(font)

        # 创建中心窗口
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # 左侧控制面板
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel, 1)

        # 右侧显示区域
        display_panel = self.create_display_panel()
        main_layout.addWidget(display_panel, 2)

    def create_control_panel(self):
        panel = QWidget()
        layout = QVBoxLayout()

        # 项目信息
        project_group = QGroupBox("项目信息")
        project_layout = QVBoxLayout()

        self.project_name = QTextEdit()
        self.project_name.setPlaceholderText("输入项目名称...")
        self.project_name.setMaximumHeight(30)
        project_layout.addWidget(QLabel("项目名称:"))
        project_layout.addWidget(self.project_name)

        project_group.setLayout(project_layout)
        layout.addWidget(project_group)

        # 视频输入
        input_group = QGroupBox("视频输入")
        input_layout = QVBoxLayout()

        self.video1_btn = QPushButton("选择视频1")
        self.video1_btn.clicked.connect(lambda: self.select_video(1))
        self.video1_label = QLabel("未选择")
        self.video1_label.setWordWrap(True)

        self.video2_btn = QPushButton("选择视频2")
        self.video2_btn.clicked.connect(lambda: self.select_video(2))
        self.video2_label = QLabel("未选择")
        self.video2_label.setWordWrap(True)

        input_layout.addWidget(QLabel("视频1:"))
        input_layout.addWidget(self.video1_btn)
        input_layout.addWidget(self.video1_label)
        input_layout.addWidget(QLabel("视频2:"))
        input_layout.addWidget(self.video2_btn)
        input_layout.addWidget(self.video2_label)

        input_group.setLayout(input_layout)
        layout.addWidget(input_group)

        # 参数设置
        params_group = QGroupBox("匹配参数")
        params_layout = QVBoxLayout()

        # 相似度阈值
        similarity_layout = QHBoxLayout()
        similarity_layout.addWidget(QLabel("相似度阈值:"))
        self.similarity_spin = QDoubleSpinBox()
        self.similarity_spin.setRange(0.1, 1.0)
        self.similarity_spin.setValue(0.7)
        self.similarity_spin.setSingleStep(0.05)
        similarity_layout.addWidget(self.similarity_spin)
        params_layout.addLayout(similarity_layout)

        # 最大匹配数
        max_matches_layout = QHBoxLayout()
        max_matches_layout.addWidget(QLabel("最大匹配数:"))
        self.max_matches_spin = QSpinBox()
        self.max_matches_spin.setRange(1, 100)
        self.max_matches_spin.setValue(20)
        max_matches_layout.addWidget(self.max_matches_spin)
        params_layout.addLayout(max_matches_layout)

        # 帧采样间隔
        interval_layout = QHBoxLayout()
        interval_layout.addWidget(QLabel("帧采样间隔(秒):"))
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(0.1, 5.0)
        self.interval_spin.setValue(0.5)
        self.interval_spin.setSingleStep(0.1)
        interval_layout.addWidget(self.interval_spin)
        params_layout.addLayout(interval_layout)

        # 匹配算法
        algorithm_layout = QHBoxLayout()
        algorithm_layout.addWidget(QLabel("匹配算法:"))
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["cosine", "euclidean", "faiss"])
        algorithm_layout.addWidget(self.algorithm_combo)
        params_layout.addLayout(algorithm_layout)

        # 高级选项
        self.temporal_check = QCheckBox("启用时间一致性检查")
        self.temporal_check.setChecked(True)
        params_layout.addWidget(self.temporal_check)

        self.spatial_check = QCheckBox("启用空间匹配")
        self.spatial_check.setChecked(True)
        params_layout.addWidget(self.spatial_check)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        # 处理控制
        process_group = QGroupBox("处理控制")
        process_layout = QVBoxLayout()

        self.process_btn = QPushButton("开始处理")
        self.process_btn.clicked.connect(self.start_processing)
        self.process_btn.setEnabled(False)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)

        self.status_label = QLabel("准备就绪")
        self.status_label.setWordWrap(True)

        process_layout.addWidget(self.process_btn)
        process_layout.addWidget(self.progress_bar)
        process_layout.addWidget(self.status_label)

        process_group.setLayout(process_layout)
        layout.addWidget(process_group)

        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QVBoxLayout()

        self.output_btn = QPushButton("选择输出路径")
        self.output_btn.clicked.connect(self.select_output_path)
        self.output_label = QLabel("未选择")
        self.output_label.setWordWrap(True)

        output_layout.addWidget(QLabel("输出路径:"))
        output_layout.addWidget(self.output_btn)
        output_layout.addWidget(self.output_label)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def create_display_panel(self):
        panel = QTabWidget()

        # 预览标签页
        preview_tab = QWidget()
        preview_layout = QVBoxLayout()

        # 视频预览
        video_preview_group = QGroupBox("视频预览")
        video_layout = QHBoxLayout()

        self.video1_preview = QLabel()
        self.video1_preview.setAlignment(Qt.AlignCenter)
        self.video1_preview.setText("视频1预览")
        self.video1_preview.setStyleSheet("border: 1px solid gray; background-color: #f0f0f0;")
        self.video1_preview.setMinimumSize(320, 240)

        self.video2_preview = QLabel()
        self.video2_preview.setAlignment(Qt.AlignCenter)
        self.video2_preview.setText("视频2预览")
        self.video2_preview.setStyleSheet("border: 1px solid gray; background-color: #f0f0f0;")
        self.video2_preview.setMinimumSize(320, 240)

        video_layout.addWidget(self.video1_preview)
        video_layout.addWidget(self.video2_preview)
        video_preview_group.setLayout(video_layout)
        preview_layout.addWidget(video_preview_group)

        # 匹配结果显示
        matches_group = QGroupBox("匹配结果")
        matches_layout = QVBoxLayout()

        self.matches_list = QListWidget()
        matches_layout.addWidget(self.matches_list)

        matches_group.setLayout(matches_layout)
        preview_layout.addWidget(matches_group)

        preview_tab.setLayout(preview_layout)
        panel.addTab(preview_tab, "预览")

        # 日志标签页
        log_tab = QWidget()
        log_layout = QVBoxLayout()

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)

        log_tab.setLayout(log_layout)
        panel.addTab(log_tab, "处理日志")

        return panel

    def select_video(self, video_num):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"选择视频{video_num}",
            "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv)"
        )

        if file_path:
            if video_num == 1:
                self.current_video1 = file_path
                self.video1_label.setText(os.path.basename(file_path))
                self.update_video_preview(file_path, 1)
            else:
                self.current_video2 = file_path
                self.video2_label.setText(os.path.basename(file_path))
                self.update_video_preview(file_path, 2)

            self.check_ready_state()

    def update_video_preview(self, video_path, preview_num):
        # 提取视频第一帧作为预览
        cap = cv2.VideoCapture(video_path)
        success, frame = cap.read()
        if success:
            # 调整尺寸
            frame = cv2.resize(frame, (320, 240))
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 转换为QPixmap
            height, width, channel = frame_rgb.shape
            bytes_per_line = 3 * width
            q_img = QPixmap.fromImage(
                QImage(frame_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
            )

            if preview_num == 1:
                self.video1_preview.setPixmap(q_img)
            else:
                self.video2_preview.setPixmap(q_img)

        cap.release()

    def select_output_path(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "选择输出文件",
            "",
            "MP4文件 (*.mp4)"
        )

        if file_path:
            self.output_path = file_path
            self.output_label.setText(os.path.basename(file_path))
            self.check_ready_state()

    def check_ready_state(self):
        ready = (self.current_video1 is not None and
                 self.current_video2 is not None and
                 hasattr(self, 'output_path'))
        self.process_btn.setEnabled(ready)

    def start_processing(self):
        if not all([self.current_video1, self.current_video2, hasattr(self, 'output_path')]):
            QMessageBox.warning(self, "错误", "请先选择输入视频和输出路径")
            return

        # 更新系统配置
        config = {
            'similarity_threshold': self.similarity_spin.value(),
            'max_matches': self.max_matches_spin.value(),
            'frame_interval': self.interval_spin.value(),
            'matching_algorithm': self.algorithm_combo.currentText(),
            'use_temporal_matching': self.temporal_check.isChecked(),
            'use_spatial_matching': self.spatial_check.isChecked()
        }

        self.system.update_config(config)

        # 禁用处理按钮
        self.process_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 启动处理线程
        self.processing_thread = ProcessingThread(
            self.system, self.current_video1, self.current_video2,
            self.output_path, config
        )
        self.processing_thread.progress_updated.connect(self.update_progress)
        self.processing_thread.message_updated.connect(self.update_status)
        self.processing_thread.finished_processing.connect(self.processing_finished)
        self.processing_thread.error_occurred.connect(self.processing_error)
        self.processing_thread.start()

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def update_status(self, message):
        self.status_label.setText(message)
        self.log_text.append(f"[INFO] {message}")

    def processing_finished(self, output_path):
        self.process_btn.setEnabled(True)
        self.status_label.setText("处理完成！")
        QMessageBox.information(self, "完成", f"视频已生成: {output_path}")

        # 显示匹配结果
        self.show_matching_results()

    def processing_error(self, error_message):
        self.process_btn.setEnabled(True)
        self.status_label.setText("处理出错")
        self.log_text.append(f"[ERROR] {error_message}")
        QMessageBox.critical(self, "错误", f"处理过程中出错:\n{error_message}")

    def show_matching_results(self):
        # 这里可以显示找到的匹配点
        self.matches_list.clear()
        if hasattr(self.system, 'last_matches'):
            for match in self.system.last_matches:
                item_text = (f"时间: {match['video1_time']:.2f}s -> {match['video2_time']:.2f}s "
                             f"(相似度: {match['similarity']:.3f})")
                self.matches_list.addItem(item_text)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()