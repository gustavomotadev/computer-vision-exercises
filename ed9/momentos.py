import cv2
import numpy as np
import matplotlib.pyplot as plt

caminho_imagem = '00_original.jpg'
caminho_binaria = '01_imagem_binaria__.jpg'
caminho_centroide = '02_centroide__.jpg'
caminho_eixos = '03_eixos__.jpg'
caminho_elipse = '04_elipse__.jpg'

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


def imprimir_matriz(matriz, titulo):

    print(f'\n{titulo}:\n')
    print(' ' + np.array2string(
        matriz,
        precision=4,
        suppress_small=True,
        sign='+',
        separator=' '
    ).replace('[', '|').replace(']', '|')[1:-1] + ' ')


def segmentar_canal_v_morfologia(imagem_rgb, limiar, tam_abertura, tam_fechamento):

    imagem_hsv = cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2HSV)
    canal_v = imagem_hsv[:, :, 2]

    imagem_binaria = (canal_v > limiar).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_abertura, tam_abertura))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_fechamento, tam_fechamento))

    imagem_aberta = cv2.morphologyEx(imagem_binaria, cv2.MORPH_OPEN, kernel_open)
    imagem_fechada = cv2.morphologyEx(imagem_aberta, cv2.MORPH_CLOSE, kernel_close)

    return imagem_fechada


def extrair_momentos_e_orientacao(imagem_binaria):

    momentos = cv2.moments(imagem_binaria, binaryImage=True)

    m00 = float(momentos['m00'])
    m10 = float(momentos['m10'])
    m01 = float(momentos['m01'])

    u_c = m10 / m00 if m00 != 0 else 0.0
    v_c = m01 / m00 if m00 != 0 else 0.0

    mu20 = float(momentos['mu20'])
    mu02 = float(momentos['mu02'])
    mu11 = float(momentos['mu11'])

    matriz_j = np.array([
        [mu20, mu11],
        [mu11, mu02]
    ], dtype=np.float64)

    autovalores, autovetores = np.linalg.eigh(matriz_j)
    ordem = np.argsort(autovalores)[::-1]
    autovalores_ord = autovalores[ordem]
    autovetores_ord = autovetores[:, ordem]

    lambda_max = float(autovalores_ord[0])
    lambda_min = float(autovalores_ord[1])
    vetor_principal = autovetores_ord[:, 0]
    vetor_secundario = autovetores_ord[:, 1]

    theta_rad = float(np.arctan2(vetor_principal[1], vetor_principal[0]))
    theta_graus = float(np.degrees(theta_rad))

    return {
        'm00': m00,
        'm10': m10,
        'm01': m01,
        'u_c': u_c,
        'v_c': v_c,
        'mu20': mu20,
        'mu02': mu02,
        'mu11': mu11,
        'matriz_j': matriz_j,
        'lambda_max': lambda_max,
        'lambda_min': lambda_min,
        'vetor_principal': vetor_principal,
        'vetor_secundario': vetor_secundario,
        'theta_rad': theta_rad,
        'theta_graus': theta_graus
    }


def calcular_elipse_equivalente(m00, lambda_max, lambda_min, theta_graus):

    if m00 > 0 and lambda_max > 0 and lambda_min > 0:
        sigma_max = np.sqrt(lambda_max / m00)
        sigma_min = np.sqrt(lambda_min / m00)
        eixo_maior = int(round(4.0 * sigma_max))
        eixo_menor = int(round(4.0 * sigma_min))
    else:
        eixo_maior = 1
        eixo_menor = 1

    return (max(1, eixo_maior), max(1, eixo_menor), theta_graus)


def desenhar_eixos(imagem):

    imagem_eixos = imagem.copy()

    comprimento_eixo = max(largura, altura)

    dx_p = np.cos(theta_rad) * comprimento_eixo
    dy_p = np.sin(theta_rad) * comprimento_eixo
    dx_s = -np.sin(theta_rad) * comprimento_eixo
    dy_s = np.cos(theta_rad) * comprimento_eixo

    p1_eixo_p = (int(round(u_c - dx_p)), int(round(v_c - dy_p)))
    p2_eixo_p = (int(round(u_c + dx_p)), int(round(v_c + dy_p)))
    p1_eixo_s = (int(round(u_c - dx_s)), int(round(v_c - dy_s)))
    p2_eixo_s = (int(round(u_c + dx_s)), int(round(v_c + dy_s)))

    cv2.line(imagem_eixos, p1_eixo_p, p2_eixo_p, (0, 255, 0), 2)
    cv2.line(imagem_eixos, p1_eixo_s, p2_eixo_s, (0, 255, 0), 2)

    return imagem_eixos


if __name__ == '__main__':

    # carregar imagem e obter largura e altura
    imagem_original = carregar_imagem_rgb(caminho_imagem)
    altura, largura = imagem_original.shape[:2]

    # segmentação via canal V do HSV com opreações de abertura e fechamento
    limiar_v = 45
    kernel_abertura = 5
    kernel_fechamento = 5
    imagem_binaria = segmentar_canal_v_morfologia(
        imagem_original,
        limiar_v,
        kernel_abertura,
        kernel_fechamento
    )

    # legendar imagens
    original_leg = legendar_imagem(imagem_original, 'Original', 64, 64, (255, 255, 255))
    binaria_visual = (imagem_binaria * 255).astype(np.uint8)
    binaria_leg = legendar_imagem(binaria_visual, 'Imagem Binária', 64, 64, 255)

    # combinar imagens
    combinado_binaria = h_concat([original_leg, para_rgb(binaria_leg)])
    salvar_imagem_rgb(caminho_binaria, combinado_binaria, formato_salvamento)

    # contagem total de pixels selecionados na imagem binária
    contagem_pixels = int(np.sum(imagem_binaria == 1))
    print(f'\nContagem total de pixels selecionados na imagem binária: {contagem_pixels}')

    # momentos m00, m10, m01 e coordenadas do centroide
    metricas = extrair_momentos_e_orientacao(imagem_binaria)
    m00 = metricas['m00']
    m10 = metricas['m10']
    m01 = metricas['m01']
    u_c = metricas['u_c']
    v_c = metricas['v_c']

    # imprimir momentos e centroide
    print(f'\nMomento m00: {m00:.1f} | Contagem de pixels: {contagem_pixels} | Iguais: {int(round(m00)) == contagem_pixels}')
    print(f'Momentos de primeira ordem: m10 = {m10:.2f}, m01 = {m01:.2f}')
    print(f'Coordenadas do centroide: u = {u_c:.2f}, v = {v_c:.2f}')

    # inserir linhas vermelhas cruzando o centroide
    imagem_centroide = para_rgb(binaria_visual)
    u_int = int(round(u_c))
    v_int = int(round(v_c))
    cv2.line(imagem_centroide, (0, v_int), (largura - 1, v_int), (255, 0, 0), 2)
    cv2.line(imagem_centroide, (u_int, 0), (u_int, altura - 1), (255, 0, 0), 2)

    # legendar e salvar imagem
    imagem_centroide_leg = legendar_imagem(imagem_centroide, 'Centroide (Vermelho)', 64, 64, (255, 255, 255))
    salvar_imagem_rgb(caminho_centroide, imagem_centroide_leg, formato_salvamento)

    # momentos centrais de segunda ordem
    mu20 = metricas['mu20']
    mu02 = metricas['mu02']
    mu11 = metricas['mu11']

    # imprimir momentos
    print('\nMomentos centrais de segunda ordem:')
    print(f'mu20 = {mu20:.4f}')
    print(f'mu02 = {mu02:.4f}')
    print(f'mu11 = {mu11:.4f}')

    # matriz_J
    matriz_j = metricas['matriz_j']

    # imprimir matriz
    imprimir_matriz(matriz_j, 'matriz_J')

    # autovalores e autovetores ordenados
    lambda_max = metricas['lambda_max']
    lambda_min = metricas['lambda_min']
    vetor_principal = metricas['vetor_principal']
    vetor_secundario = metricas['vetor_secundario']

    # impressão dos autovalores e autovetores
    print('\nAutovalores e autovetores ordenados (maior para o menor):')
    print(f'Autovalor principal (lambda_max): {lambda_max:.4f}')
    print(f'Autovalor secundário (lambda_min): {lambda_min:.4f}')
    print(f'Autovetor associado ao eixo principal: [{vetor_principal[0]:.4f}, {vetor_principal[1]:.4f}]')
    print(f'Autovetor associado ao eixo secundário: [{vetor_secundario[0]:.4f}, {vetor_secundario[1]:.4f}]')

    # orientação theta
    theta_rad = metricas['theta_rad']
    theta_graus = metricas['theta_graus']

    # impressao do angulo theta
    print(f'Orientação principal (theta): {theta_graus:.2f} graus ({theta_rad:.4f} rad)')

    # desenhar eixos perpendiculares em verde sobre a imagem com centroide
    imagem_eixos = desenhar_eixos(imagem_centroide)

    # legendar e salvar
    imagem_eixos_leg = legendar_imagem(imagem_eixos, 'Eixos (Verde)', 64, 64, (255, 255, 255))
    salvar_imagem_rgb(caminho_eixos, imagem_eixos_leg, formato_salvamento)

    # calcular elipse equivalente
    eixo_maior, eixo_menor, angulo_elipse = calcular_elipse_equivalente(
        m00,
        lambda_max,
        lambda_min,
        theta_graus
    )
    imagem_elipse = imagem_eixos.copy()

    # desenhar elipse equivalente em azul sobre imagem com eixos
    cv2.ellipse( imagem_elipse, (u_int, v_int), (eixo_maior, eixo_menor), angulo_elipse, 
        0, 360, (0, 0, 255), 2)

    # legendar e salvar
    imagem_elipse_leg = legendar_imagem(imagem_elipse, 'Elipse (Azul)', 64, 64, (255, 255, 255))
    salvar_imagem_rgb(caminho_elipse, imagem_elipse_leg, formato_salvamento)

    # calcular medida de alongamento sqrt(lambda_max / lambda_min)
    alongamento = float(np.sqrt(lambda_max / lambda_min)) if lambda_min > 0 else 0.0

    # imprimir medida de alongamento
    print(f'\nMedida de alongamento (sqrt(lambda_max / lambda_min)): {alongamento:.4f}')

    # translação: 200 pixels para baixo e 20 pixels para a esquerda
    matriz_translacao = np.float32([
        [1.0, 0.0, -20.0],
        [0.0, 1.0, 200.0]
    ])
    imagem_binaria_transladada = cv2.warpAffine(
        imagem_binaria,
        matriz_translacao,
        (largura, altura),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # calcular medidas novamente para a imagem transladada
    metricas_trans = extrair_momentos_e_orientacao(imagem_binaria_transladada)

    # imprimir novas medidas
    print('\nComparação: Original vs. Transladada (-20 u, +200 v):')
    print_cabecalho(['Medida', 'Original', 'Transladada'])
    print(f"{'m00':<12} | {m00:<16.2f} | {metricas_trans['m00']:<16.2f}")
    print(f"{'m10':<12} | {m10:<16.2f} | {metricas_trans['m10']:<16.2f}")
    print(f"{'m01':<12} | {m01:<16.2f} | {metricas_trans['m01']:<16.2f}")
    print(f"{'u_c':<12} | {u_c:<16.4f} | {metricas_trans['u_c']:<16.4f}")
    print(f"{'v_c':<12} | {v_c:<16.4f} | {metricas_trans['v_c']:<16.4f}")
    print(f"{'mu20':<12} | {mu20:<16.4f} | {metricas_trans['mu20']:<16.4f}")
    print(f"{'mu02':<12} | {mu02:<16.4f} | {metricas_trans['mu02']:<16.4f}")
    print(f"{'mu11':<12} | {mu11:<16.4f} | {metricas_trans['mu11']:<16.4f}")
    print(f"{'theta (deg)':<12} | {theta_graus:<16.4f} | {metricas_trans['theta_graus']:<16.4f}")

    # identificar quais medidas se alteraram e quais se mantiveram aproximadamente iguais
    tolerancia_relativa = 1e-3
    nomes_comparados = ['m00', 'm10', 'm01', 'u_c', 'v_c', 'mu20', 'mu02', 'mu11', 'theta_graus']
    alteradas = []
    mantidas = []

    for nome in nomes_comparados:
        val_orig = metricas[nome]
        val_trans = metricas_trans[nome]
        denominador = max(abs(val_orig), 1.0)
        if abs(val_trans - val_orig) / denominador <= tolerancia_relativa:
            mantidas.append(nome)
        else:
            alteradas.append(nome)

    # imprimir resultado
    print('\nMedidas que se alteraram após a translação:', ', '.join(alteradas))
    print('Medidas que se mantiveram aproximadamente iguais após a translação:', ', '.join(mantidas))