from pathlib import Path
import cv2
import numpy as np


def save_normalized_chromaticity(
    bgr: np.ndarray, out_dir: Path, eps: float = 1e-6
) -> None:
    """Calcula e salva os canais r, g, b de cromaticidade normalizada e diferenças em uint8."""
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

    r_final = np.clip(r_norm * 255.0, 0, 255).astype(np.uint8)
    g_final = np.clip(g_norm * 255.0, 0, 255).astype(np.uint8)
    b_final = np.clip(b_norm * 255.0, 0, 255).astype(np.uint8)

    r_minus_g = np.clip((r_norm - g_norm) * 255.0, 0, 255).astype(np.uint8)
    r_minus_b = np.clip((r_norm - b_norm) * 255.0, 0, 255).astype(np.uint8)
    max_norm_gb = np.maximum(g_norm, b_norm)
    r_minus_max = np.clip((r_norm - max_norm_gb) * 255.0, 0, 255).astype(np.uint8)

    cv2.imwrite(str(out_dir / "08_r_norm__.png"), r_final)
    cv2.imwrite(str(out_dir / "09_g_norm__.png"), g_final)
    cv2.imwrite(str(out_dir / "10_b_norm__.png"), b_final)
    cv2.imwrite(str(out_dir / "11_r_minus_g__.png"), r_minus_g)
    cv2.imwrite(str(out_dir / "12_r_minus_b__.png"), r_minus_b)
    cv2.imwrite(str(out_dir / "13_r_minus_max__.png"), r_minus_max)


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
    cv2.imwrite(str(out_dir / "01_R__.png"), r_ch)
    cv2.imwrite(str(out_dir / "02_G__.png"), g_ch)
    cv2.imwrite(str(out_dir / "03_B__.png"), b_ch)

    # Escala de cinza
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(out_dir / "04_gray__.png"), gray)

    # Canais HSV (H em [0, 179], S e V em [0, 255] no OpenCV)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    cv2.imwrite(str(out_dir / "05_H__.png"), h_ch)
    cv2.imwrite(str(out_dir / "06_S__.png"), s_ch)
    cv2.imwrite(str(out_dir / "07_V__.png"), v_ch)

    # Cromaticidade normalizada r, g, b
    save_normalized_chromaticity(bgr, out_dir)

    print(f"Canais salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    export_channels(image_path="teste2__.jpg", output_dir="canais_saida")