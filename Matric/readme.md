```bash
pip install librosa opencv-python ffmpeg-python scipy torch torchvision

ffmpeg -framerate 25 -i %d.jpg -c:v libx264 -crf 10 -pix_fmt yuv420p gt.mp4
```