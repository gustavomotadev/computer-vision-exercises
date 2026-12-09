import sys
import cv2
import numpy as np
import math
import time
import csv

formato_salvamento = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

epsilon = 1e-6

matriz_homografia = np.array([
    [0.0,     -0.9102, 1952.5904],
    [-0.9236,  0.0,    1081.7977],
    [0.0,      0.0,       1.0   ]
], dtype=np.float32)
matriz_homografia_inversa = np.linalg.inv(matriz_homografia)

def uint8_para_float32(imagem):

    return imagem.astype(np.float32) / 255.0

def obter_tempos(video, caminho):

    tempos = []

    print(f'Analisando arquivo {caminho}:')
    counter = 0
    while True:
        retorno, _ = video.read()

        print(f'\r{'Quadro '+str(counter)+('.'*(counter%4)):<20}', end='')
        counter += 1
        if not retorno:
            break

        tempo_ms = video.get(cv2.CAP_PROP_POS_MSEC)
        tempos.append(tempo_ms / 1000.0)

    print(f'\nArquivo {caminho} analisado.\n')

    return tempos

def obter_resolucao(video):

    medidas = {}

    medidas['largura'] = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    medidas['altura'] = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    return medidas

def leitura_metadados_video(video, caminho):

    tempos = obter_tempos(video, caminho)

    medidas = obter_resolucao(video)

    medidas['total_quadros'] = len(tempos)

    medidas['taxa_quadros'] = medidas['total_quadros'] / (tempos[-1] + tempos[1])

    return tempos, medidas

def imprimir_medidas_video(medidas):

    print(f'Largura | Altura | Taxa de Quadros | Total de Quadros')

    print(f'{medidas['largura']:<7} | {medidas['altura']:<6} | {medidas['taxa_quadros']:<15.2f} | {medidas['total_quadros']:<16}\n')

def obter_3_canais(imagem):
    return imagem[:, :, 0], imagem[:, :, 1], imagem[:, :, 2]

def calcular_cromaticidade(imagem):

    altura, largura = imagem.shape[:2]

    canal_r, canal_g, canal_b = obter_3_canais(imagem)

    soma_rgb = canal_r.astype(np.float32) + canal_g + canal_b

    imagem_croma = np.zeros((altura, largura, 3), dtype=np.float32)
    mascara_valida = soma_rgb > epsilon

    imagem_croma[mascara_valida, 0] = canal_r[mascara_valida] / soma_rgb[mascara_valida]
    imagem_croma[mascara_valida, 1] = canal_g[mascara_valida] / soma_rgb[mascara_valida]
    imagem_croma[mascara_valida, 2] = canal_b[mascara_valida] / soma_rgb[mascara_valida]

    imagem_croma = np.clip(imagem_croma, 0.0, 1.0).astype(np.float32)

    return imagem_croma

def segmentacao(imagem):

    limiar = 45

    # cromaticidade
    imagem_croma = calcular_cromaticidade(imagem)

    # separar canais
    canal_r, canal_g, canal_b = obter_3_canais(imagem_croma)

    # croma r - max(g, b)
    max_g_b = np.maximum(canal_g, canal_b)
    r_menos_max = canal_r - max_g_b
    croma_final = np.clip(r_menos_max * 255.0, 0, 255).astype(np.uint8)

    # limiarização binária com limiar
    _, imagem_binaria = cv2.threshold(croma_final, limiar, 255, cv2.THRESH_BINARY)

    return imagem_binaria

def remocao_ruido(imagem_binaria):

    tamanho_kernel_abertura = (11, 11)
    tamanho_kernel_fechamento = (11, 11)
    area_minima = 5000

    # abertura (erosão seguida de dilatação) para remover pixels soltos e pequenos ruídos
    kernel_abertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tamanho_kernel_abertura)
    imagem_aberta = cv2.morphologyEx(imagem_binaria, cv2.MORPH_OPEN, kernel_abertura)

    # remover blobs menores antes do fechamento para evitar que se reconectem
    num_rotulos, rotulos, dados, centroides = cv2.connectedComponentsWithStats(imagem_aberta, connectivity=4)
    # rotulo 0 é o fundo
    for rotulo in range(1, num_rotulos):
        area = dados[rotulo, cv2.CC_STAT_AREA]
        if area < area_minima:
            imagem_aberta[rotulos == rotulo] = 0

    # fechamento (dilatação seguida de erosão) para fechar pequenos furos no objeto
    kernel_fechamento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tamanho_kernel_fechamento)
    imagem_fechada = cv2.morphologyEx(imagem_aberta, cv2.MORPH_CLOSE, kernel_fechamento)

    # obter contornos
    contornos, _ = cv2.findContours(imagem_fechada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # diferenciar retangulo de cruz
    escolhido = 0
    score_escolhido = 0
    area_escolhido = 0
    for i in range(len(contornos)):

        # calcular area para medidas e descartar eventuais blobs menores
        area = cv2.contourArea(contornos[i])
        if area < area_minima:
            continue

        (_, _), (largura_bb, altura_bb), _ = cv2.minAreaRect(contornos[i])
        area_bb = largura_bb*altura_bb
        extensao = area / area_bb if area_bb > epsilon else 0

        fecho_convexo = cv2.convexHull(contornos[i])
        area_convexa = cv2.contourArea(fecho_convexo)
        solidez = area / area_convexa if area_convexa > epsilon else 0

        score = (extensao+solidez)/2
        if score > score_escolhido:
            score_escolhido = score
            escolhido = i
            area_escolhido = area

    # print(f'Extensão: {extensao} | Solidez: {solidez}')

    binaria_final = np.zeros_like(imagem_binaria, dtype=np.uint8)
    cv2.drawContours(binaria_final, contornos, contourIdx=escolhido, color=255, thickness=cv2.FILLED)

    return binaria_final, contornos[escolhido], extensao, solidez, area_escolhido

def obter_indices_teste(total_quadros, numero_quadros):

    return [i*(total_quadros//numero_quadros) for i in range(numero_quadros)]

def obter_quadro(video, indice):

    retorno = video.set(cv2.CAP_PROP_POS_FRAMES, indice)

    if not retorno:
        return None

    retorno, quadro = video.read()
    if not retorno:
        return None

    quadro = cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB)

    return quadro

def testar_segmentacao(video, total_quadros, numero_quadros):

    for indice in obter_indices_teste(total_quadros, numero_quadros):

        quadro = obter_quadro(video, indice)

        resultado, _, _, _, _ = remocao_ruido(segmentacao(quadro))

        cv2.imwrite(f"quadros\\quadro_{indice}__.jpg", resultado, formato_salvamento)

def produto_escalar(theta1_rad, theta2_rad):
    v1 = (math.cos(theta1_rad), math.sin(theta1_rad))
    v2 = (math.cos(theta2_rad), math.sin(theta2_rad))
    return v1[0]*v2[0]+v1[1]*v2[1]

def ajustar_orientacao(theta_rad, ultimo_theta_rad):
    # theta_rad = math.pi - theta_rad
    thetas = [theta_rad, theta_rad+(math.pi)]
    # thetas = list(filter(lambda t: t >= 0 and t <= 2*math.pi, thetas))
    thetas = [zero_dois_pi(t) for t in thetas]
    return max(thetas, key=lambda t: produto_escalar(t, ultimo_theta_rad))

def produzir_video_segmentado(video, medidas, caminho):

    nome, _ = caminho.rsplit(".", 1)
    caminho = f"{nome}_segmentado.mp4"

    saida = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*'mp4v'), 
        medidas['taxa_quadros'], (medidas['largura'], medidas['altura']))
    if not saida.isOpened():
        return False

    retorno = video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if not retorno:
        return False

    print(f'Gerando arquivo {caminho}:')
    counter = 0
    ultimo_theta_rad = 0
    while True:
        retorno, quadro = video.read()
        print(f'\r{'Quadro '+str(counter)+('.'*(counter%4)):<20}', end='')
        counter += 1
        if not retorno:
            break
        quadro = cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB)
    
        resultado, _, _, _, _ = remocao_ruido(segmentacao(quadro))

        u_c, v_c, theta_rad = calcular_centroide_orientacao(resultado)
        theta_rad = ajustar_orientacao(theta_rad, ultimo_theta_rad)
        ultimo_theta_rad = theta_rad
        print(f'Centroide: {u_c:.1f}, {v_c:.1f} | Orientação: {np.rad2deg(theta_rad):.1f}')

        resultado = cv2.cvtColor(resultado, cv2.COLOR_RGB2BGR)
        saida.write(resultado)

    saida.release()

    print(f'\nArquivo {caminho} salvo.\n')

    return True

def calcular_centroide_orientacao(imagem_binaria):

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
    autovetores_ord = autovetores[:, ordem]
    vetor_principal = autovetores_ord[:, 0]

    theta_rad = float(np.arctan2(vetor_principal[1], vetor_principal[0]))
    # theta_rad = (2*math.pi) - theta_rad

    return u_c, v_c, theta_rad

def legendar_imagem(imagem, legenda, x, y, cor):

    cv2.putText(
        imagem,
        text=legenda,
        org=(x, y),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=2.5,
        color=cor,
        thickness=1,
        lineType=cv2.LINE_AA
    )

    return imagem

def desenhar_orientacao(imagem, centroide_u, centroide_v, orientacao):

    u1 = centroide_u - math.cos(orientacao)*200
    v1 = centroide_v - math.sin(orientacao)*200
    u2 = centroide_u + math.cos(orientacao)*200
    v2 = centroide_v + math.sin(orientacao)*200

    cv2.arrowedLine(
        imagem,
        (round(u1), round(v1)),
        (round(u2), round(v2)),
        (255, 255, 0),
        thickness=12,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

def desenhar_eixos_imagem(imagem, centro_u, centro_v, orientacao):

    eixou_1 = centro_u + 200
    eixou_2 = centro_v
    
    eixov_1 = centro_u
    eixov_2 = centro_v + 200

    ori_u = centro_u + math.cos(orientacao)*200
    ori_v = centro_v + math.sin(orientacao)*200

    cv2.arrowedLine(
        imagem,
        (round(centro_u), round(centro_v)),
        (round(eixou_1), round(eixou_2)),
        (255, 32, 0),
        thickness=8,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

    cv2.arrowedLine(
        imagem,
        (round(centro_u), round(centro_v)),
        (round(eixov_1), round(eixov_2)),
        (255, 32, 0),
        thickness=8,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

    legendar_imagem(imagem, 'u', centro_u+210, centro_v, (255, 32, 0))
    legendar_imagem(imagem, 'v', centro_u+10, centro_v+245, (255, 32, 0))

    cv2.arrowedLine(
        imagem,
        (round(centro_u), round(centro_v)),
        (round(ori_u), round(ori_v)),
        (255, 255, 0),
        thickness=8,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

def desenhar_eixos_mundo(imagem, centro_u, centro_v, orientacao):

    eixox_u = centro_u
    eixox_v = centro_v - 200
    
    eixoy_u = centro_u - 200
    eixoy_v = centro_v

    ori_u = centro_u + math.cos(orientacao)*200
    ori_v = centro_v + math.sin(orientacao)*200 

    cv2.arrowedLine(
        imagem,
        (round(centro_u), round(centro_v)),
        (round(eixox_u), round(eixox_v)),
        (0, 224, 0),
        thickness=8,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

    cv2.arrowedLine(
        imagem,
        (round(centro_u), round(centro_v)),
        (round(eixoy_u), round(eixoy_v)),
        (0, 224, 0),
        thickness=8,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

    legendar_imagem(imagem, 'x', centro_u, centro_v-210, (0, 224, 0))
    legendar_imagem(imagem, 'y', centro_u-240, centro_v-10, (0, 224, 0))

    cv2.arrowedLine(
        imagem,
        (round(centro_u), round(centro_v)),
        (round(ori_u), round(ori_v)),
        (255, 255, 0),
        thickness=8,
        line_type=cv2.LINE_AA,
        shift=0,
        tipLength=0.15
    )

def zero_dois_pi(phi_rad):
    return phi_rad % (2 * math.pi)

def desenhar_trajetoria(imagem, posicoes):

    if len(posicoes) < 2:
        return

    for i in range(len(posicoes)-1):
        cv2.line(
            imagem,
            posicoes[i],
            posicoes[i+1],
            (255, 0, 0),
            thickness=4,
            lineType=cv2.LINE_AA,
            shift=0
        )

def produzir_video_anotado(video, medidas, caminho, tempos, inicio=0, fim=sys.maxsize):

    nome, _ = caminho.rsplit(".", 1)
    caminho = f"{nome}_anotado.mp4"
    caminho_seg = f"{nome}_segmentado.mp4"

    caminho_csv = f"{nome}.csv"
    arquivo_csv = open(caminho_csv, "w", encoding="utf-8")
    escritor_csv = csv.writer(arquivo_csv)
    escritor_csv.writerow(['n_quadro', 't_quadro', 'cent_u', 'cent_v', 'theta', 'cent_x', 'cent_y', 'phi', 'extensao', 'solidez', 'area', 't_exec', 't_total'])

    saida = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*'mp4v'), 
        medidas['taxa_quadros'], (medidas['largura'], medidas['altura']))
    saida_seg = cv2.VideoWriter(caminho_seg, cv2.VideoWriter_fourcc(*'mp4v'), 
        medidas['taxa_quadros'], (medidas['largura'], medidas['altura']))
    if not saida.isOpened() or not saida_seg.isOpened():
        return False

    retorno = video.set(cv2.CAP_PROP_POS_FRAMES, inicio)
    if not retorno:
        return False

    print(f'Gerando arquivos {caminho}, {caminho_seg} e {caminho_csv}:')
    contador = inicio
    ultimo_theta_rad = 0
    posicoes = []
    while contador <= fim:
        timer_total = time.perf_counter()

        retorno, quadro = video.read()
        if not retorno:
            break

        print(f'\r{'Quadro '+str(contador)+('.'*(contador%4)):<20}', end='')

        # bgr para rgb (leitura é bgr por padrão)
        quadro = cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB)

        timer_execucao = time.perf_counter()
        # segmentacao
        binario, contorno, extensao, solidez, area = remocao_ruido(segmentacao(quadro))

        # obter centroide e orientacao
        u_c, v_c, theta_rad = calcular_centroide_orientacao(binario)
        theta_rad = ajustar_orientacao(theta_rad, ultimo_theta_rad)
        ultimo_theta_rad = theta_rad
        posicoes.append((round(u_c), round(v_c)))

        # homografia
        x_w, y_w, phi_rad = homografia_posicao_orientacao(u_c, v_c, theta_rad)
        phi_rad = zero_dois_pi(phi_rad)
        tempo_execucao = time.perf_counter() - timer_execucao

        # anotar imagem
        desenhar_trajetoria(quadro, posicoes)
        cv2.drawContours(quadro, [contorno], contourIdx=0, color=(255, 0, 0), thickness=cv2.FILLED)
        cv2.drawContours(quadro, [contorno], contourIdx=0, color=(0, 255, 0), thickness=5)
        cv2.circle(quadro, (round(u_c), round(v_c)), 30, (0, 255, 255), cv2.FILLED, cv2.LINE_AA, 0)
        desenhar_orientacao(quadro, u_c, v_c, theta_rad)
        legenda_cent_ori = f'[Plano da Imagem] Centroide: {u_c:.1f} px, {v_c:.1f} px | Orientação: {theta_rad:.3f} rad ({np.rad2deg(theta_rad):.1f}°)'
        legendar_imagem(quadro, legenda_cent_ori, 32, 80, (255, 32, 0))
        legenda_cent_ori_h = f'[Plano do Mundo] Centroide: {x_w:.1f} mm, {y_w:.1f} mm | Orientação: {phi_rad:.3f} rad ({np.rad2deg(phi_rad):.1f}°)'
        legendar_imagem(quadro, legenda_cent_ori_h, 32, 180, (0, 224, 0))
        legendar_imagem(quadro, f'Quadro {contador}', 32, 280, (224, 0, 200))
        desenhar_eixos_imagem(quadro, 210, medidas['altura']-260, theta_rad)
        desenhar_eixos_mundo(quadro, medidas['largura']-210, medidas['altura']-210, theta_rad)
        # rgb para bgr (escrita é bgr por padrão)
        quadro = cv2.cvtColor(quadro, cv2.COLOR_RGB2BGR)
        # salvar
        saida.write(quadro)
        saida_seg.write(cv2.cvtColor(binario, cv2.COLOR_RGB2BGR))

        tempo_total = time.perf_counter() - timer_total

        # escrever csv
        escritor_csv.writerow([contador, tempos[contador], u_c, v_c, theta_rad, x_w, y_w, phi_rad, extensao, solidez, area, tempo_execucao, tempo_total])
        contador += 1

    arquivo_csv.close()
    saida.release()
    saida_seg.release()

    print(f'\nArquivos {caminho}, {caminho_seg} e {caminho_csv} salvos.\n')

    return True

def homografia_ponto(ponto_u, ponto_v):

    ponto_homogeneo_img = np.array([ponto_u, ponto_v, 1.0], dtype=np.float32)

    ponto_homogeneo_mundo = np.matmul(matriz_homografia_inversa, ponto_homogeneo_img)

    x_w = float(ponto_homogeneo_mundo[0] / ponto_homogeneo_mundo[2])
    y_w = float(ponto_homogeneo_mundo[1] / ponto_homogeneo_mundo[2])

    return x_w, y_w

def homografia_posicao_orientacao(centroide_u, centroide_v, orientacao):

    x_w, y_w = homografia_ponto(centroide_u, centroide_v)

    u2 = centroide_u + math.cos(orientacao)*200
    v2 = centroide_v + math.sin(orientacao)*200

    p2_x, p2_y = homografia_ponto(u2, v2)

    phi = math.atan2(p2_y-y_w, p2_x-x_w)

    return x_w, y_w, phi

if __name__ == '__main__':

    if len(sys.argv) != 2 and len(sys.argv) != 4:
        print("Uso: python pose.py <video> [quadro_inicio] [quadro_fim]")
        exit(1)

    inicio = int(sys.argv[2]) if len(sys.argv) == 4 else 0
    fim = int(sys.argv[3]) if len(sys.argv) == 4 else sys.maxsize

    caminho_video = sys.argv[1]

    video_original = cv2.VideoCapture(caminho_video)

    tempos, medidas = leitura_metadados_video(video_original, caminho_video)

    imprimir_medidas_video(medidas)

    # testar_segmentacao(video_original, medidas['total_quadros'], 10)

    # produzir_video_segmentado(video_original, medidas, caminho_video)

    produzir_video_anotado(video_original, medidas, caminho_video, tempos, inicio, fim)
    
    video_original.release()