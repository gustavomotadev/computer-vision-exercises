from pathlib import Path
import cv2
import numpy as np


def save_normalized_chromaticity(
    bgr: np.ndarray, out_dir: Path, eps: float = 1e-6
) -> None:
    """Calcula e salva os canais r, g, b de cromaticidade normalizada em uint8."""
    # Converte para float32 para evitar overflow e divisão inteira
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    total = r + g + b
    valid = total > eps

    r_norm = np.zeros_like(r, dtype=np.float32)
    g_norm = np.zeros_like(g, dtype=np.float32)
    b_norm = np.zeros_like(b, dtype=np.float32)

    r_norm[valid] = r[valid] / total[valid]
    g_norm[valid] = g[valid] / total[valid]
    b_norm[valid] = b[valid] / total[valid]

    cv2.imwrite(
        str(out_dir / "r_norm__.png"), np.clip(r_norm * 255.0, 0, 255).astype(np.uint8)
    )
    cv2.imwrite(
        str(out_dir / "g_norm__.png"), np.clip(g_norm * 255.0, 0, 255).astype(np.uint8)
    )
    cv2.imwrite(
        str(out_dir / "b_norm__.png"), np.clip(b_norm * 255.0, 0, 255).astype(np.uint8)
    )


def export_channels(
    image_path: str = "entrada.jpg", output_dir: str = "canais_saida"
) -> None:
    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Arquivo de imagem não encontrado: {src_path}")

    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Falha ao decodificar a imagem: {src_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Canais BGR no OpenCV
    b_ch, g_ch, r_ch = cv2.split(bgr)
    cv2.imwrite(str(out_dir / "R__.png"), r_ch)
    cv2.imwrite(str(out_dir / "G__.png"), g_ch)
    cv2.imwrite(str(out_dir / "B__.png"), b_ch)

    # Escala de cinza
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(out_dir / "gray__.png"), gray)

    # Canais HSV (H em [0, 179], S e V em [0, 255] no OpenCV)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    cv2.imwrite(str(out_dir / "H__.png"), h_ch)
    cv2.imwrite(str(out_dir / "S__.png"), s_ch)
    cv2.imwrite(str(out_dir / "V__.png"), v_ch)

    # Cromaticidade normalizada r, g, b
    save_normalized_chromaticity(bgr, out_dir)

    print(f"Canais salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    export_channels(image_path="00_original.jpg", output_dir="canais_saida")