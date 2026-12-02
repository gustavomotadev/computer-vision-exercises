import cv2
import numpy as np
import matplotlib.pyplot as plt

caminho_imagem = 'original.jpg'
caminho_cromaticidade = 'cromaticidade__.jpg'
caminho_plano_cromaticidade = 'plano_cromaticidade__.jpg'
caminho_comparacao_croma = 'comparacao_croma__.jpg'
caminho_kmeans_k3 = 'kmeans_k3__.jpg'
caminho_kmeans_comparacao = 'kmeans_comparacao__.jpg'
caminho_sse_k5 = 'sse_k5__.jpg'
caminho_comparacao_kmeans_k5 = 'comparacao_kmeans_k5__.jpg'
caminho_comparacao_metodos = 'comparacao_metodos__.jpg'
caminho_comparacao_mascaras = 'comparacao_mascaras__.jpg'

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


def calcular_cromaticidade(imagem):

    altura, largura = imagem.shape[:2]

    canal_r = imagem[:, :, 0].astype(np.float32)
    canal_g = imagem[:, :, 1].astype(np.float32)
    canal_b = imagem[:, :, 2].astype(np.float32)

    soma_rgb = canal_r + canal_g + canal_b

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


def desenhar_plano_cromaticidade(coords_r, coords_g, titulo, nome_arquivo, pontos_destaque=None):

    r_arr = np.asarray(coords_r, dtype=np.float32).ravel()
    g_arr = np.asarray(coords_g, dtype=np.float32).ravel()

    mascara_validos = ~((r_arr == 0) & (g_arr == 0))
    r_validos = r_arr[mascara_validos]
    g_validos = g_arr[mascara_validos]

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100, facecolor='white')
    ax.set_facecolor('white')

    ax.scatter(r_validos, g_validos, s=4, alpha=0.35, color='royalblue', edgecolors='none', label='Pixels (r, g)')
    ax.scatter([1.0 / 3.0], [1.0 / 3.0], s=120, marker='D', color='red', edgecolors='black', linewidths=1.2, zorder=5, label='Branco')

    if pontos_destaque is not None and len(pontos_destaque) > 0:
        pts_arr = np.asarray(pontos_destaque, dtype=np.float32)
        ax.scatter(
            pts_arr[:, 0],
            pts_arr[:, 1],
            s=110,
            marker='^',
            color='gold',
            edgecolors='black',
            linewidths=1.2,
            zorder=6,
            label='Objeto de Interesse'
        )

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


def imprimir_medidas_pixels_interesse(imagem, imagem_chroma, pixels):

    print('\nMedidas de alguns pixels do objeto de interesse:')
    print_cabecalho(['u', 'v', 'R', 'G', 'B', 'r', 'g'])
    for u, v in pixels:
        r_canal, g_canal, b_canal = imagem[v, u]
        r_chroma = float(imagem_chroma[v, u, 0])
        g_chroma = float(imagem_chroma[v, u, 1])
        print(f'{u:<3} | {v:<3} | {str(r_canal):<4} | {str(g_canal):<4} | {str(b_canal):<4} | {r_chroma:<8.4f} | {g_chroma:<8.4f}')


def imagem_para_matriz_pixels(imagem):

    altura, largura, canais = imagem.shape
    return imagem.reshape((altura * largura, canais)).astype(np.float32)


def aplicar_kmeans(matriz_pixels, k, altura, largura, tentativas=10):

    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, etiquetas, centroides = cv2.kmeans(
        matriz_pixels,
        k,
        None,
        criterio,
        tentativas,
        cv2.KMEANS_PP_CENTERS
    )

    etiquetas_2d = etiquetas.reshape((altura, largura))
    centroides_uint8 = np.uint8(np.round(centroides))
    imagem_reconstituida = centroides_uint8[etiquetas.flatten()].reshape((altura, largura, 3))

    return etiquetas_2d, centroides, imagem_reconstituida


def imprimir_centroides(centroides, k):

    print(f'\nCentróides encontrados (K = {k}):')
    print_cabecalho(['Cluster', 'R', 'G', 'B'])
    for idx, centroide in enumerate(centroides):
        print(f'{idx:<7} | {centroide[0]:<8.2f} | {centroide[1]:<8.2f} | {centroide[2]:<8.2f}')


def kmeans_com_historico_sse(matriz_pixels, k, max_iter=30, tol=1e-4, seed=42):

    rng = np.random.default_rng(seed)
    n_amostras = matriz_pixels.shape[0]
    indices_iniciais = rng.choice(n_amostras, size=k, replace=False)
    centroides = matriz_pixels[indices_iniciais].copy()

    historico_sse = []

    for _ in range(max_iter):
        distancias_quad = np.sum((matriz_pixels[:, None, :] - centroides[None, :, :]) ** 2, axis=2)
        etiquetas = np.argmin(distancias_quad, axis=1)
        sse = float(np.sum(np.min(distancias_quad, axis=1)))
        historico_sse.append(sse)

        novos_centroides = np.zeros_like(centroides)
        for j in range(k):
            pontos_cluster = matriz_pixels[etiquetas == j]
            if len(pontos_cluster) > 0:
                novos_centroides[j] = np.mean(pontos_cluster, axis=0)
            else:
                novos_centroides[j] = matriz_pixels[rng.integers(0, n_amostras)]

        deslocamento = np.linalg.norm(novos_centroides - centroides)
        centroides = novos_centroides

        if deslocamento <= tol:
            distancias_quad = np.sum((matriz_pixels[:, None, :] - centroides[None, :, :]) ** 2, axis=2)
            historico_sse.append(float(np.sum(np.min(distancias_quad, axis=1))))
            break

    return historico_sse


def desenhar_grafico_sse(historico_sse, titulo, nome_arquivo):

    iteracoes = list(range(1, len(historico_sse) + 1))

    fig, ax = plt.subplots(figsize=(1024 / 100, 512 / 100), dpi=100, facecolor='white')
    ax.set_facecolor('white')

    ax.plot(iteracoes, historico_sse, marker='o', color='royalblue', linewidth=2.0, markersize=6)
    ax.set_title(titulo, color='black', fontsize=14)
    ax.set_xlabel('Iteração', color='black', fontsize=12)
    ax.set_ylabel('SSE (Sum of Squared Errors)', color='black', fontsize=12)
    ax.set_xticks(iteracoes)
    ax.tick_params(colors='black')
    ax.grid(True, linestyle='--', alpha=0.5)

    for spine in ax.spines.values():
        spine.set_edgecolor('black')

    plt.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches="tight", pad_inches=0.2, pil_kwargs={'quality': 98})
    plt.close(fig)


def selecionar_centroide_interesse(imagem, centroides, pixels):

    cores_pixels = np.array([imagem[v, u] for u, v in pixels], dtype=np.float32)
    cor_media_objeto = np.mean(cores_pixels, axis=0)

    distancias = np.linalg.norm(centroides - cor_media_objeto, axis=1)
    indice_escolhido = int(np.argmin(distancias))

    return indice_escolhido, centroides[indice_escolhido]


def analisar_mascara(mascara, pixels, nome_mascara):

    total_selecionados = int(np.sum(mascara))
    coords_v, coords_u = np.where(mascara)

    if total_selecionados > 0:
        centroide_u = float(np.mean(coords_u))
        centroide_v = float(np.mean(coords_v))
        u_min, u_max = int(np.min(coords_u)), int(np.max(coords_u))
        v_min, v_max = int(np.min(coords_v)), int(np.max(coords_v))
    else:
        centroide_u, centroide_v = 0.0, 0.0
        u_min, u_max, v_min, v_max = 0, 0, 0, 0

    pertencentes = sum(1 for u, v in pixels if bool(mascara[v, u]))

    print(f'\nAnálise da {nome_mascara}:')
    print(f'Pixels selecionados: {total_selecionados}')
    print(f'Centróide geométrico (u, v): ({centroide_u:.2f}, {centroide_v:.2f})')
    print(f'Bounding box (u_min, u_max, v_min, v_max): ({u_min}, {u_max}, {v_min}, {v_max})')
    print(f'Pixels de referência pertencentes à máscara: {pertencentes} de {len(pixels)}')


def gerar_imagem_comparacao_mascaras(mascara_1, mascara_2):

    altura, largura = mascara_1.shape
    imagem_comparacao = np.zeros((altura, largura, 3), dtype=np.uint8)

    apenas_1 = mascara_1 & (~mascara_2)
    apenas_2 = (~mascara_1) & mascara_2
    ambas = mascara_1 & mascara_2

    imagem_comparacao[apenas_1] = [255, 0, 0]
    imagem_comparacao[apenas_2] = [0, 0, 255]
    imagem_comparacao[ambas] = [255, 0, 255]

    return imagem_comparacao


if __name__ == '__main__':

    # 1. Carregue a imagem como uma imagem colorida RGB com níveis inteiros de 0 a 255
    imagem_original = carregar_imagem_rgb(caminho_imagem)
    altura, largura = imagem_original.shape[:2]

    # 2. Determine largura, altura, número de canais, tipo de dado e número total de pixels
    print('\nInformações da Imagem Original:')
    print_cabecalho()
    print_medidas_imagem(imagem_original)

    # 3. Imprima no terminal o objeto de interesse
    print('\nObjeto de interesse: peça vermelha')

    # 4. Aplique calcular_cromaticidade na imagem original
    imagem_chroma = calcular_cromaticidade(imagem_original)

    # 5. Verifique a soma da cromaticidade e imprima no terminal
    soma_ok = verificar_soma_cromaticidade(imagem_chroma)
    print(f'\nVerificação r + g + b == 1 (pixels não nulos): {"Bem-sucedida" if soma_ok else "Falhou"}.')

    # 6. Crie imagens cópias dos canais r e g de imagem_chroma
    chroma_r_img = (imagem_chroma[:, :, 0] * 255).astype(np.uint8)
    chroma_g_img = (imagem_chroma[:, :, 1] * 255).astype(np.uint8)

    # 7. Legende as duas imagens com x=64, y=64 e cor branca
    chroma_r_leg = legendar_imagem(chroma_r_img, 'Chroma r', 64, 64, 255)
    chroma_g_leg = legendar_imagem(chroma_g_img, 'Chroma g', 64, 64, 255)

    # 8. Combine as duas imagens usando h_concat e salve
    cromaticidade_combinada = h_concat([chroma_r_leg, chroma_g_leg])
    salvar_imagem_rgb(caminho_cromaticidade, cromaticidade_combinada, formato_salvamento)

    # 9. Medidas dos pixels do objeto de interesse
    pixels_interesse = [
        [582, 471],
        [474, 472],
        [457, 534],
        [518, 585],
        [542, 574],
        [517, 468]
    ]
    imprimir_medidas_pixels_interesse(imagem_original, imagem_chroma, pixels_interesse)

    # 10 e 11. Desenhar plano de cromaticidade com os pixels de interesse destacados
    pontos_rg_interesse = [
        [float(imagem_chroma[v, u, 0]), float(imagem_chroma[v, u, 1])]
        for u, v in pixels_interesse
    ]
    desenhar_plano_cromaticidade(
        imagem_chroma[:, :, 0],
        imagem_chroma[:, :, 1],
        'Plano de Cromaticidade',
        caminho_plano_cromaticidade,
        pontos_destaque=pontos_rg_interesse
    )

    # 12. Imprima os limites de cromaticidade utilizados
    print('\nLimites de cromaticidade utilizados: ')
    print('r > 0.4')
    print('g + 0.5*r < 0.6')
    print('g + 0.5*r > 0.4')

    # 13. Crie a máscara binária por cromaticidade
    canal_r_chroma = imagem_chroma[:, :, 0]
    canal_g_chroma = imagem_chroma[:, :, 1]
    mascara_croma = (
        (canal_r_chroma > 0.4)
        & ((canal_g_chroma + 0.5 * canal_r_chroma) < 0.6)
        & ((canal_g_chroma + 0.5 * canal_r_chroma) > 0.4)
    )

    # 14. Aplique a máscara binária na imagem original
    imagem_objeto = np.zeros_like(imagem_original)
    imagem_objeto[mascara_croma] = imagem_original[mascara_croma]

    # 15. Legende original, máscara binária (x255) e imagem_objeto
    original_leg = legendar_imagem(imagem_original, 'Original', 64, 64, (255, 255, 255))
    mascara_croma_uint8 = (mascara_croma.astype(np.uint8)) * 255
    mascara_croma_leg = legendar_imagem(mascara_croma_uint8, 'Máscara (Croma)', 64, 64, 255)
    imagem_objeto_leg = legendar_imagem(imagem_objeto, 'Objeto (Croma)', 64, 64, (255, 255, 255))

    # 16. Combine com hv_concat (original, plano de cromaticidade salvo, máscara e objeto)
    imagem_plano_salva = carregar_imagem_rgb(caminho_plano_cromaticidade)
    imagem_plano_redim = cv2.resize(imagem_plano_salva, (largura, altura), interpolation=cv2.INTER_AREA)

    grade_croma = hv_concat([
        [original_leg, imagem_plano_redim],
        [para_rgb(mascara_croma_leg), imagem_objeto_leg]
    ])
    salvar_imagem_rgb(caminho_comparacao_croma, grade_croma, formato_salvamento)

    # 17, 18 e 19. Converta imagem RGB em matriz (largura * altura x 3) float32 e confirme dimensão
    matriz_pixels = imagem_para_matriz_pixels(imagem_original)
    total_pixels_esperado = largura * altura
    print(f'\nDimensão da matriz de pixels: {matriz_pixels.shape[0]} linhas x {matriz_pixels.shape[1]} colunas')
    print(f'Confirmação (largura * altura == {total_pixels_esperado}): {matriz_pixels.shape == (total_pixels_esperado, 3)}')

    # 20, 21, 22, 23 e 24. K-means com K = 3
    etiquetas_k3, centroides_k3, imagem_k3 = aplicar_kmeans(matriz_pixels, 3, altura, largura)
    imprimir_centroides(centroides_k3, 3)
    imagem_k3_leg = legendar_imagem(imagem_k3, 'K-means (K = 3)', 64, 64, (255, 255, 255))

    combinado_k3 = h_concat([original_leg, imagem_k3_leg])
    salvar_imagem_rgb(caminho_kmeans_k3, combinado_k3, formato_salvamento)

    # 25, 26, 27, 28 e 29. K-means para K = 2, K = 4 e K = 5
    etiquetas_k2, centroides_k2, imagem_k2 = aplicar_kmeans(matriz_pixels, 2, altura, largura)
    imprimir_centroides(centroides_k2, 2)
    imagem_k2_leg = legendar_imagem(imagem_k2, 'K-means (K = 2)', 64, 64, (255, 255, 255))

    etiquetas_k4, centroides_k4, imagem_k4 = aplicar_kmeans(matriz_pixels, 4, altura, largura)
    imprimir_centroides(centroides_k4, 4)
    imagem_k4_leg = legendar_imagem(imagem_k4, 'K-means (K = 4)', 64, 64, (255, 255, 255))

    etiquetas_k5, centroides_k5, imagem_k5 = aplicar_kmeans(matriz_pixels, 5, altura, largura)
    imprimir_centroides(centroides_k5, 5)
    imagem_k5_leg = legendar_imagem(imagem_k5, 'K-means (K = 5)', 64, 64, (255, 255, 255))

    grade_kmeans = hv_concat([
        [imagem_k2_leg, imagem_k3_leg],
        [imagem_k4_leg, imagem_k5_leg]
    ])
    salvar_imagem_rgb(caminho_kmeans_comparacao, grade_kmeans, formato_salvamento)

    # 30, 31 e 32. Novo K-means para K = 5 registrando SSE por iteração e gerando gráfico
    historico_sse_k5 = kmeans_com_historico_sse(matriz_pixels, 5)
    desenhar_grafico_sse(
        historico_sse_k5,
        'Evolução do SSE por Iteração no K-means (K = 5)',
        caminho_sse_k5
    )

    # 33 e 34. Selecione e imprima o centróide de K = 5 que melhor representa os 6 pontos de interesse
    indice_centroide_escolhido, centroide_escolhido = selecionar_centroide_interesse(
        imagem_original,
        centroides_k5,
        pixels_interesse
    )
    print(
        f'\nCentróide escolhido para representar o objeto de interesse (Cluster {indice_centroide_escolhido}): '
        f'({centroide_escolhido[0]:.2f}, {centroide_escolhido[1]:.2f}, {centroide_escolhido[2]:.2f})'
    )

    # 35, 36, 37 e 38. Máscara K-means (K = 5), imagem segmentada, legendas e hv_concat
    mascara_kmeans = (etiquetas_k5 == indice_centroide_escolhido)
    imagem_objeto_kmeans = np.zeros_like(imagem_original)
    imagem_objeto_kmeans[mascara_kmeans] = imagem_original[mascara_kmeans]

    mascara_kmeans_uint8 = (mascara_kmeans.astype(np.uint8)) * 255
    mascara_kmeans_leg = legendar_imagem(mascara_kmeans_uint8, 'Máscara (K-means)', 64, 64, 255)
    imagem_objeto_kmeans_leg = legendar_imagem(imagem_objeto_kmeans, 'Objeto (K-means)', 64, 64, (255, 255, 255))

    grade_kmeans_k5 = hv_concat([
        [original_leg, imagem_k5_leg],
        [para_rgb(mascara_kmeans_leg), imagem_objeto_kmeans_leg]
    ])
    salvar_imagem_rgb(caminho_comparacao_kmeans_k5, grade_kmeans_k5, formato_salvamento)

    # 39. Análise comparativa das duas máscaras
    analisar_mascara(mascara_croma, pixels_interesse, 'Máscara (Croma)')
    analisar_mascara(mascara_kmeans, pixels_interesse, 'Máscara (K-means)')

    # 40. Combine em hv_concat as máscaras e objetos segmentados pelos dois métodos
    grade_metodos = hv_concat([
        [para_rgb(mascara_croma_leg), para_rgb(mascara_kmeans_leg)],
        [imagem_objeto_leg, imagem_objeto_kmeans_leg]
    ])
    salvar_imagem_rgb(caminho_comparacao_metodos, grade_metodos, formato_salvamento)

    # 41. Cálculo da interseção, união e Índice de Jaccard
    intersecao = int(np.sum(mascara_croma & mascara_kmeans))
    uniao = int(np.sum(mascara_croma | mascara_kmeans))
    indice_jaccard = (intersecao / uniao) if uniao > 0 else 0.0

    print('\nComparação Quantitativa entre as Máscaras:')
    print(f'Pixels na interseção: {intersecao}')
    print(f'Pixels na união: {uniao}')
    print(f'Índice de Jaccard (IoU): {indice_jaccard:.4f}')

    # 42 e 43. Imagem colorida RGB de comparação entre as máscaras, legendada e salva
    imagem_comp_mascaras = gerar_imagem_comparacao_mascaras(mascara_croma, mascara_kmeans)
    imagem_comp_mascaras_leg = legendar_imagem(imagem_comp_mascaras, 'Comparação de Máscaras', 64, 64, (255, 255, 255))
    salvar_imagem_rgb(caminho_comparacao_mascaras, imagem_comp_mascaras_leg, formato_salvamento)