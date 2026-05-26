import os


def check_video_files():
    print("=" * 60)
    print("视频文件检查工具")
    print("=" * 60)

    # 检查默认路径
    default_paths = [
        'C:/Users/Public/Desktop/frame_matching_system/test/video(2).mp4',
        'C:/Users/Public/Desktop/frame_matching_system/test/video(3).mp4'
    ]

    for path in default_paths:
        exists = os.path.exists(path)
        status = "✓ 存在" if exists else "✗ 不存在"
        print(f"{status}: {path}")

    print("\n" + "=" * 60)
    print("解决方案:")

    # 检查test目录
    test_dir = 'C:/Users/Public/Desktop/frame_matching_system/test'
    if os.path.exists(test_dir):
        print(f"\ntest目录内容 ({test_dir}):")
        files = os.listdir(test_dir)
        if files:
            for file in files:
                print(f"  - {file}")
        else:
            print("  (空目录)")
    else:
        print(f"\n✗ test目录不存在: {test_dir}")

    print("\n请确保视频文件存在于上述路径中，或使用以下命令指定正确路径:")
    print('python main.py --video1 "您的视频1路径" --video2 "您的视频2路径"')


if __name__ == '__main__':
    check_video_files()