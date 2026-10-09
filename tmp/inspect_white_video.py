import argparse
from pathlib import Path

import cv2


parser = argparse.ArgumentParser()
parser.add_argument("video")
parser.add_argument("output")
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
capture = cv2.VideoCapture(args.video)
if not capture.isOpened():
    raise RuntimeError("cannot open video")
frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
fps = capture.get(cv2.CAP_PROP_FPS)
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"frames={frames} fps={fps} size={width}x{height} seconds={frames/fps if fps else 0:.2f}")
count = 18
tiles = []
for index in range(count):
    frame_number = round(index * (frames - 1) / (count - 1))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    okay, frame = capture.read()
    if not okay:
        continue
    path = output / f"frame_{frame_number:06d}.jpg"
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    tile_width = 400
    tile_height = round(tile_width * height / width)
    tile = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, f"{frame_number/fps:.1f}s  #{frame_number}", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(tile, f"{frame_number/fps:.1f}s  #{frame_number}", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    tiles.append(tile)
capture.release()
for start in range(0, len(tiles), 9):
    group = tiles[start:start + 9]
    blank = group[0] * 0
    while len(group) < 9:
        group.append(blank)
    sheet = cv2.vconcat([cv2.hconcat(group[row:row + 3]) for row in (0, 3, 6)])
    cv2.imwrite(str(output / f"contact_{start // 9 + 1}.jpg"), sheet,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
