import cv2
import numpy as np
import os


def test_video_writing():
    """测试视频写入功能"""
    print("测试视频写入功能...")

    # 测试不同的输出路径
    test_paths = [
        "test_output.mp4",
        "./test_output.mp4",
        "output/test_output.mp4",
        "test_output.avi"
    ]

    for output_path in test_paths:
        print(f"\n测试路径: {output_path}")

        # 确保目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 测试不同的编码器
        codecs = [
            ('mp4v', 'MP4V'),
            ('xvid', 'XVID'),
            ('mjpg', 'MJPG'),
            ('avc1', 'H264')
        ]

        for codec_name, codec_desc in codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec_name)
                out = cv2.VideoWriter(output_path, fourcc, 30, (640, 480))

                if out.isOpened():
                    # 写入测试帧
                    for i in range(30):  # 1秒视频
                        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                        out.write(frame)

                    out.release()

                    if os.path.exists(output_path):
                        file_size = os.path.getsize(output_path)
                        print(f"  ✓ {codec_desc}: 成功 ({file_size} bytes)")
                        os.remove(output_path)  # 清理测试文件
                    else:
                        print(f"  ✗ {codec_desc}: 文件未创建")
                else:
                    print(f"  ✗ {codec_desc}: 无法打开")

            except Exception as e:
                print(f"  ✗ {codec_desc}: 错误 - {e}")


if __name__ == '__main__':
    test_video_writing()