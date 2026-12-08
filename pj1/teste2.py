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

    img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Falha ao decodificar a imagem: {src_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Limiarização binária no canal V com limiar 45
    _, mask = cv2.threshold(img, threshold_value, 255, cv2.THRESH_BINARY)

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
        image_path="r_minus_max2__.png",
        output_dir="canais_saida",
        output_name="14_binaria__.png",
        threshold_value=45,
        open_kernel_size=(11, 11),
        close_kernel_size=(3, 3),
    )