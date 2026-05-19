import cv2


def read_video(video_path):
    """
    Membaca video dari path dan mengembalikan list of frames (numpy arrays).
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Tidak bisa membuka video: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    print(f"  ✓ Video dibaca: {len(frames)} frame dari '{video_path}'")
    return frames


def save_video(frames, output_path, fps=24):
    """
    Menyimpan list of frames sebagai file video MP4.
    """
    if not frames:
        print("  [!] Tidak ada frame untuk disimpan.")
        return

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in frames:
        out.write(frame)

    out.release()
    print(f"  ✓ Video disimpan ke: '{output_path}' ({len(frames)} frame, {fps} fps)")