from pathlib import Path
import cv2
import numpy as np


def segment_by_value_morphology(
    image_path: str = "entrada.jpg",
    output_dir: str = "canais_saida",
    output_name: str = "mascara_v_morfologia.png",
    threshold_value: int = 45,
    open_kernel_size: tuple[int, int] = (5, 5),
    close_kernel_size: tuple[int, int] = (7, 7),
) -> np.ndarray:
    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Arquivo de imagem não encontrado: {src_path}")

    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Falha ao decodificar a imagem: {src_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Conversão para HSV e extração do canal V ([0, 255])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, _, v_ch = cv2.split(hsv)

    # 2. Limiarização binária no canal V com limiar 45
    _, mask = cv2.threshold(v_ch, threshold_value, 255, cv2.THRESH_BINARY)

    # 3. Abertura (erosão seguida de dilatação) para remover pixels soltos e pequenos ruídos
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, open_kernel_size)
    mask_opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    # 4. Fechamento (dilatação seguida de erosão) para fechar pequenos furos no objeto
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close_kernel_size)
    mask_closed = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, close_kernel)

    # 5. Salva a máscara binária final em output_dir
    out_path = out_dir / output_name
    cv2.imwrite(str(out_path), mask_closed)
    print(f"Máscara final salva em: {out_path.resolve()}")

    return mask_closed


if __name__ == "__main__":
    segment_by_value_morphology(
        image_path="00_original2.jpg",
        output_dir="canais_saida",
        output_name="mascara_v_morfologia__.png",
        threshold_value=45,
        open_kernel_size=(5, 5),
        close_kernel_size=(5, 5),
    )