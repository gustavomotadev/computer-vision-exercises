import cv2
import numpy as np
import matplotlib.pyplot as plt

caminho_imagem = 'original.jpg'
caminho_canais_rgb = 'canais_rgb__.jpg'
caminho_histogramas_rgb = 'histogramas_rgb__.jpg'
caminho_canais_hsv = 'canais_hsv__.jpg'
caminho_cromaticidade = 'cromaticidade__.jpg'
caminho_plano_cromaticidade = 'plano_cromaticidade__.jpg'
caminho_intensidade_reduzida = 'intensidade_reduzida__.jpg'
caminho_plano_cromaticidade2 = 'plano_cromaticidade2__.jpg'
caminho_comparacao_3x3 = 'comparacao_3x3__.jpg'

formato_salvamento = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

def carregar_imagem_rgb(caminho):

    imagem_bgr = cv2.imread(caminho, cv2.IMREAD_COLOR)

    if imagem_bgr is None:
        print(f'Erro ao abrir a imagem "{caminho}".')
        exit(1)

    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)

    return imagem_rgb

def salvar_imagem_rgb(caminho, imagem_rgb, parametros=None):

    if parametros is None:
        parametros = formato_salvamento

    if imagem_rgb.ndim == 3 and imagem_rgb.shape[2] == 3:
        imagem_bgr = cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(caminho, imagem_bgr, parametros)
    else:
        cv2.imwrite(caminho, imagem_rgb, parametros)

def legendar_imagem(imagem, legenda, x, y, cor):

    nova_imagem = imagem.copy()

    cv2.putText(
        nova_imagem,
        text=legenda,
        org=(x, y),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=1.5,
        color=cor,
        thickness=1,
        lineType=cv2.LINE_AA
    )

    return nova_imagem

def para_rgb(imagem):

    if imagem.ndim == 2:
        return cv2.cvtColor(imagem, cv2.COLOR_GRAY2RGB)

    return imagem.copy()

def h_concat(lista_imagens):

    altura = lista_imagens[0].shape[0]
    canais = lista_imagens[0].shape[2] if lista_imagens[0].ndim == 3 else 1
    dtype = lista_imagens[0].dtype

    if canais == 1:
        barra_vertical = np.full((altura, 4, 1), 255, dtype=dtype) if lista_imagens[0].ndim == 3 else np.full((altura, 4), 255, dtype=dtype)
    else:
        barra_vertical = np.full((altura, 4, canais), 255, dtype=dtype)

    nova_lista = [lista_imagens[0]]

    for i in range(1, len(lista_imagens)):
        nova_lista.extend([barra_vertical, lista_imagens[i]])

    return cv2.hconcat(nova_lista)

def v_concat(lista_imagens):

    largura = lista_imagens[0].shape[1]
    canais = lista_imagens[0].shape[2] if lista_imagens[0].ndim == 3 else 1
    dtype = lista_imagens[0].dtype

    if canais == 1:
        barra_horizontal = np.full((4, largura, 1), 255, dtype=dtype) if lista_imagens[0].ndim == 3 else np.full((4, largura), 255, dtype=dtype)
    else:
        barra_horizontal = np.full((4, largura, canais), 255, dtype=dtype)

    nova_lista = [lista_imagens[0]]

    for i in range(1, len(lista_imagens)):
        nova_lista.extend([barra_horizontal, lista_imagens[i]])

    return cv2.vconcat(nova_lista)

def hv_concat(imagens):

    linhas_concat = []

    for l in imagens:
        linhas_concat.append(h_concat(l))

    return v_concat(linhas_concat)

def print_cabecalho(colunas=None):

    if colunas is None:
        print(f'Largura | Altura | Canais | Tipo de Dado | Total de Pixels')
    else:
        print(' | '.join(colunas))

def print_medidas_imagem(imagem):

    altura, largura = imagem.shape[:2]
    canais = imagem.shape[2] if imagem.ndim == 3 else 1
    tipo_dado = imagem.dtype.name
    total_pixels = largura * altura

    print(f'{largura:<7} | {altura:<6} | {canais:<6} | {tipo_dado:<12} | {total_pixels:<15}')

def desenhar_histograma(histograma_r, histograma_g, histograma_b, titulo, nome_arquivo):

    imax_r = histograma_r.max()
    imax_g = histograma_g.max()
    imax_b = histograma_b.max()

    fig, axes = plt.subplots(3, 1, figsize=(1024 / 100, 768 / 100), dpi=100, facecolor='white', sharex=True)
    fig.suptitle(titulo, color='black', fontsize=14)

    dados_canais = [
        (axes[0], histograma_r, imax_r, 'red', 'Canal R'),
        (axes[1], histograma_g, imax_g, 'green', 'Canal G'),
        (axes[2], histograma_b, imax_b, 'blue', 'Canal B'),
    ]

    for ax, hist, imax, cor_barra, rotulo in dados_canais:
        ax.set_facecolor('white')
        ax.bar(range(255 + 1), hist.ravel(), width=1.0, color=cor_barra, edgecolor=cor_barra, label=rotulo)
        ax.set_ylabel('Frequência', color='black', fontsize=12)
        ax.set_xlim([0 - 1, 255 + 1])
        ax.set_ylim([0, imax if imax > 0 else 1])
        ax.set_xticks(range(0, 255 + 1, 15))
        ax.tick_params(colors='black')
        ax.legend(loc='upper right', facecolor='white', edgecolor='black')
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    axes[2].set_xlabel('Intensidade', color='black', fontsize=12)

    plt.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches="tight", pad_inches=0.2, pil_kwargs={'quality': 98})
    plt.close(fig)

def calcular_cromaticidade(imagem):

    altura, largura = imagem.shape[:2]

    canal_r = imagem[:, :, 0].astype(np.float32)
    canal_g = imagem[:, :, 1].astype(np.float32)
    canal_b = imagem[:, :, 2].astype(np.float32)

    soma_rgb = canal_r + canal_g + canal_b
    max_soma = np.max(soma_rgb)
    if max_soma > 0:
        imagem_y = (soma_rgb / max_soma).astype(np.float32)
    else:
        imagem_y = np.zeros((altura, largura), dtype=np.float32)

    imagem_chroma = np.zeros((altura, largura, 3), dtype=np.float32)
    mascara_valida = soma_rgb > 0

    imagem_chroma[mascara_valida, 0] = canal_r[mascara_valida] / soma_rgb[mascara_valida]
    imagem_chroma[mascara_valida, 1] = canal_g[mascara_valida] / soma_rgb[mascara_valida]
    imagem_chroma[mascara_valida, 2] = canal_b[mascara_valida] / soma_rgb[mascara_valida]

    imagem_chroma = np.clip(imagem_chroma, 0.0, 1.0).astype(np.float32)

    return imagem_chroma

def verificar_soma_cromaticidade(imagem_chroma, tolerancia=1e-4):

    r = imagem_chroma[:, :, 0]
    g = imagem_chroma[:, :, 1]
    b = imagem_chroma[:, :, 2]

    mascara_nao_nula = ~((r == 0) & (g == 0) & (b == 0))
    soma = r[mascara_nao_nula] + g[mascara_nao_nula] + b[mascara_nao_nula]

    return bool(np.all(np.abs(soma - 1.0) <= tolerancia))

def desenhar_plano_cromaticidade(coords_r, coords_g, titulo, nome_arquivo):

    r_arr = np.asarray(coords_r, dtype=np.float32).ravel()
    g_arr = np.asarray(coords_g, dtype=np.float32).ravel()

    mascara_validos = ~((r_arr == 0) & (g_arr == 0))
    r_validos = r_arr[mascara_validos]
    g_validos = g_arr[mascara_validos]

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100, facecolor='white')
    ax.set_facecolor('white')

    ax.scatter(r_validos, g_validos, s=4, alpha=0.35, color='royalblue', edgecolors='none', label='Pixels (r, g)')
    ax.scatter([1.0 / 3.0], [1.0 / 3.0], s=120, marker='D', color='red', edgecolors='black', linewidths=1.2, zorder=5, label='Branco')

    ax.set_title(titulo, color='black', fontsize=14)
    ax.set_xlabel('r', color='black', fontsize=12)
    ax.set_ylabel('g', color='black', fontsize=12)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])

    ticks = np.round(np.arange(0.0, 1.0 + 0.05, 0.1), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(colors='black')

    for spine in ax.spines.values():
        spine.set_edgecolor('black')

    ax.legend(loc='upper right', facecolor='white', edgecolor='black')

    plt.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches="tight", pad_inches=0.2, pil_kwargs={'quality': 98})
    plt.close(fig)

def imprimir_tabela_pixels_rgb(imagem, pixels, rotulo_titulo):

    print(f'\n{rotulo_titulo}:')
    print_cabecalho(['u', 'v', 'R', 'G', 'B', 'Cor'])
    for u, v, cor in pixels:
        r, g, b = imagem[v, u]
        print(f'{u:<3} | {v:<3} | {str(r):<8} | {str(g):<8} | {str(b):<8} | {cor}')

def imprimir_tabela_pixels_hsv(imagem_hsv, pixels, rotulo_titulo):

    print(f'\n{rotulo_titulo}:')
    print_cabecalho(['u', 'v', 'H', 'S', 'V', 'Cor'])
    for u, v, cor in pixels:
        h, s, val = imagem_hsv[v, u]
        print(f'{u:<3} | {v:<3} | {str(h):<8} | {str(s):<8} | {str(val):<8} | {cor}')

def imprimir_tabela_pixels_chroma(imagem_chroma, pixels, rotulo_titulo):

    print(f'\n{rotulo_titulo}:')
    print_cabecalho(['u', 'v', 'r', 'g', 'b', 'r+g+b', 'Cor'])
    for u, v, cor in pixels:
        r = float(imagem_chroma[v, u, 0])
        g = float(imagem_chroma[v, u, 1])
        b = float(imagem_chroma[v, u, 2])
        soma = r + g + b
        print(f'{u:<3} | {v:<3} | {r:<8.4f} | {g:<8.4f} | {b:<8.4f} | {soma:<8.4f} | {cor}')

if __name__ == '__main__':

    # carregar imagem
    imagem_original = carregar_imagem_rgb(caminho_imagem)

    # determinar e imprimir medidas
    print('\nInformações da Imagem Original:')
    print_cabecalho()
    print_medidas_imagem(imagem_original)

    # canais rgb
    canal_r = imagem_original[:, :, 0].copy()
    canal_g = imagem_original[:, :, 1].copy()
    canal_b = imagem_original[:, :, 2].copy()

    # legendar imagens
    original_leg = legendar_imagem(imagem_original, 'Original', 64, 64, 255)
    canal_r_leg = legendar_imagem(canal_r, 'Canal R', 64, 64, 255)
    canal_g_leg = legendar_imagem(canal_g, 'Canal G', 64, 64, 255)
    canal_b_leg = legendar_imagem(canal_b, 'Canal B', 64, 64, 255)

    # combinar imagens e salvar
    grade_rgb = hv_concat([
        [original_leg, para_rgb(canal_r_leg)],
        [para_rgb(canal_g_leg), para_rgb(canal_b_leg)]
    ])
    salvar_imagem_rgb(caminho_canais_rgb, grade_rgb, formato_salvamento)

    # pixels selecionados e suas cores humanamente percebidas
    pixels_selecionados = [
        (274, 233, 'Vermelho'),
        (577, 559, 'Rosa'),
        (743, 822, 'Azul')
    ]
    imprimir_tabela_pixels_rgb(imagem_original, pixels_selecionados, 'Valores RGB dos Pixels Selecionados')

    # histogramas dos canais R, G e B em vermelho, verde e azul
    histograma_r = cv2.calcHist([canal_r], [0], None, [256], [0, 255 + 1])
    histograma_g = cv2.calcHist([canal_g], [0], None, [256], [0, 255 + 1])
    histograma_b = cv2.calcHist([canal_b], [0], None, [256], [0, 255 + 1])
    desenhar_histograma(histograma_r, histograma_g, histograma_b, 'Histogramas dos Canais RGB', caminho_histogramas_rgb)

    # cópia da imagem original convertida para HSV
    imagem_hsv = cv2.cvtColor(imagem_original, cv2.COLOR_RGB2HSV)

    # canais H, S e V
    canal_h = imagem_hsv[:, :, 0].copy()
    canal_s = imagem_hsv[:, :, 1].copy()
    canal_v = imagem_hsv[:, :, 2].copy()

    # legendar canais H, S e V
    canal_h_leg = legendar_imagem(canal_h, 'Canal H', 64, 64, 255)
    canal_s_leg = legendar_imagem(canal_s, 'Canal S', 64, 64, 255)
    canal_v_leg = legendar_imagem(canal_v, 'Canal V', 64, 64, 255)

    # grade 2x2 com original legendada e canais H, S e V legendados
    grade_hsv = hv_concat([
        [original_leg, para_rgb(canal_h_leg)],
        [para_rgb(canal_s_leg), para_rgb(canal_v_leg)]
    ])
    salvar_imagem_rgb(caminho_canais_hsv, grade_hsv, formato_salvamento)

    # intervalo numérico dos canais H, S e V no OpenCV
    print('\nIntervalo Numérico dos Canais HSV (OpenCV):')
    print_cabecalho(['Canal', 'Intervalo Mínimo', 'Intervalo Máximo'])
    print(f"{'H':<5} | {0:<16} | {179:<16}")
    print(f"{'S':<5} | {0:<16} | {255:<16}")
    print(f"{'V':<5} | {0:<16} | {255:<16}")

    # valores HSV dos pixels selecionados
    imprimir_tabela_pixels_hsv(imagem_hsv, pixels_selecionados, 'Valores HSV dos Pixels Selecionados')

    # cálculo de imagem de cromaticidade
    imagem_chroma = calcular_cromaticidade(imagem_original)

    # verificação de r + g + b == 1 para pixels não nulos
    soma_ok = verificar_soma_cromaticidade(imagem_chroma)
    print(f'\nVerificação r + g + b == 1 (pixels não nulos): {"Bem-sucedida" if soma_ok else "Falhou"}.')

    # canais r, g e b de imagem_chroma legendados e combinados
    chroma_r_img = (imagem_chroma[:, :, 0] * 255).astype(np.uint8)
    chroma_g_img = (imagem_chroma[:, :, 1] * 255).astype(np.uint8)
    chroma_b_img = (imagem_chroma[:, :, 2] * 255).astype(np.uint8)

    chroma_r_leg = legendar_imagem(chroma_r_img, 'Chroma r', 64, 64, 255)
    chroma_g_leg = legendar_imagem(chroma_g_img, 'Chroma g', 64, 64, 255)
    chroma_b_leg = legendar_imagem(chroma_b_img, 'Chroma b', 64, 64, 255)

    cromaticidade_combinada = h_concat([chroma_r_leg, chroma_g_leg, chroma_b_leg])
    salvar_imagem_rgb(caminho_cromaticidade, cromaticidade_combinada, formato_salvamento)

    # valores r, g, b e r+g+b dos pixels selecionados em imagem_chroma
    imprimir_tabela_pixels_chroma(imagem_chroma, pixels_selecionados, 'Cromaticidade dos Pixels Selecionados (Original)')

    # plano de cromaticidade da imagem_chroma
    desenhar_plano_cromaticidade(
        imagem_chroma[:, :, 0],
        imagem_chroma[:, :, 1],
        'Plano de Cromaticidade',
        caminho_plano_cromaticidade
    )

    # cópia da imagem original (0 a 255) dividida por 2 e legendada
    imagem_reduzida = (imagem_original.astype(np.float32) / 2.0).astype(np.uint8)
    reduzida_leg = legendar_imagem(imagem_reduzida, 'Intensidade Reduzida', 64, 64, 255)

    # combinação horizontal da original legendada e intensidade reduzida legendada
    combinado_reduzida = h_concat([original_leg, reduzida_leg])
    salvar_imagem_rgb(caminho_intensidade_reduzida, combinado_reduzida, formato_salvamento)

    # valores RGB dos pixels selecionados na imagem de intensidade reduzida
    imprimir_tabela_pixels_rgb(imagem_reduzida, pixels_selecionados, 'Valores RGB dos Pixels Selecionados (Intensidade Reduzida)')

    # cromaticidade da imagem de intensidade reduzida
    imagem_chroma_reduzida = calcular_cromaticidade(imagem_reduzida)

    # valores r, g, b e r+g+b dos pixels selecionados em imagem_chroma_reduzida
    imprimir_tabela_pixels_chroma(imagem_chroma_reduzida, pixels_selecionados, 'Cromaticidade dos Pixels Selecionados (Intensidade Reduzida)')

    # plano de cromaticidade da imagem_chroma_reduzida
    desenhar_plano_cromaticidade(
        imagem_chroma_reduzida[:, :, 0],
        imagem_chroma_reduzida[:, :, 1],
        'Plano de Cromaticidade',
        caminho_plano_cromaticidade2
    )

    # grade 3x3 das várias imagens geradas
    grade_3x3 = hv_concat([
        [original_leg, para_rgb(chroma_r_leg), para_rgb(chroma_g_leg)],
        [para_rgb(canal_r_leg), para_rgb(canal_g_leg), para_rgb(canal_b_leg)],
        [para_rgb(canal_h_leg), para_rgb(canal_s_leg), para_rgb(canal_v_leg)]
    ])
    salvar_imagem_rgb(caminho_comparacao_3x3, grade_3x3, formato_salvamento)
