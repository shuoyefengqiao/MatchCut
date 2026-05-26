import os


def fix_cv2_error():
    """修复cv2.COLOR_BTR2RGB拼写错误"""

    file_path = "core/embedding_extractor.py"

    if not os.path.exists(file_path):
        print(f"错误: 文件不存在 {file_path}")
        return

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 修复拼写错误
    if 'cv2.COLOR_BTR2RGB' in content:
        content = content.replace('cv2.COLOR_BTR2RGB', 'cv2.COLOR_BGR2RGB')
        print("已修复 cv2.COLOR_BTR2RGB 拼写错误")
    else:
        print("未找到需要修复的错误")
        return

    # 写回文件
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print("修复完成！")


if __name__ == '__main__':
    fix_cv2_error()