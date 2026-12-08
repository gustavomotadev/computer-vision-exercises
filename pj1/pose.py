import sys
import cv2
import numpy as np

formato_salvamento = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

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

    epsilon = 1e-6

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

def segmentacao_customizada(imagem):

    limiar = 45
    tamanho_kernel_abertura = (11, 11)
    tamanho_kernel_fechamento = (11, 11)

    # cromaticidade
    imagem_croma = calcular_cromaticidade(imagem)

    # separar canais
    canal_r, canal_g, canal_b = obter_3_canais(imagem_croma)

    # croma r - max(g, b)
    max_g_b = np.maximum(canal_g, canal_b)
    r_menos_max = canal_r - max_g_b
    croma_final = np.clip(r_menos_max * 255.0, 0, 255).astype(np.uint8)

    # limiarização binária com limiar
    _, mascara = cv2.threshold(croma_final, limiar, 255, cv2.THRESH_BINARY)

    # abertura (erosão seguida de dilatação) para remover pixels soltos e pequenos ruídos
    kernel_abertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tamanho_kernel_abertura)
    mascara_aberta = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel_abertura)

    # fechamento (dilatação seguida de erosão) para fechar pequenos furos no objeto
    kernel_fechamento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tamanho_kernel_fechamento)
    mascara_fechada = cv2.morphologyEx(mascara_aberta, cv2.MORPH_CLOSE, kernel_fechamento)

    return mascara_fechada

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

        resultado = segmentacao_customizada(quadro)

        cv2.imwrite(f"quadros\\quadro_{indice}__.jpg", resultado, formato_salvamento)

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
    while True:
        retorno, quadro = video.read()

        print(f'\r{'Quadro '+str(counter)+('.'*(counter%4)):<20}', end='')
        counter += 1
        if not retorno:
            break
    
        quadro = cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB)

        resultado = segmentacao_customizada(quadro)

        resultado = cv2.cvtColor(resultado, cv2.COLOR_RGB2BGR)

        saida.write(resultado)

    saida.release()

    print(f'\nArquivo {caminho} salvo.\n')

    return True

if __name__ == '__main__':

    if len(sys.argv) < 2:
        print("Uso: python pose.py <video>")
        exit(1)

    caminho_video = sys.argv[1]

    video_original = cv2.VideoCapture(caminho_video)

    tempos, medidas = leitura_metadados_video(video_original, caminho_video)

    imprimir_medidas_video(medidas)

    # testar_segmentacao(video_original, medidas['total_quadros'], 10)

    produzir_video_segmentado(video_original, medidas, caminho_video)

    video_original.release()