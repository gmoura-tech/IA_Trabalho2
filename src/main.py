import pandas as pd
import numpy as np
import io
import zipfile
from PIL import Image

with zipfile.ZipFile("/workspaces/IA_Trabalho2/data/val.zip", "r") as zf:
    with zf.open("val/zubat/zubat_33.png") as arquivo_png:
        img = Image.open(io.BytesIO(arquivo_png.read()))
        print(img.format, img.size)
        img.show()
