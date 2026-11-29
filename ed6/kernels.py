import cv2
import numpy as np
import matplotlib.pyplot as plt

caminho_imagem = 'original.jpg'
caminho_media = 'media__.jpg'

formato_salvamento = [int(cv2.IMWRITE_JPEG_QUALITY), 98]

def carregar_imagem(caminho):

    imagem = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)

    if imagem is None:
        print(f'Erro ao abrir a imagem "{caminho}".')
        exit(1)

    return imagem

def legendar_imagem(imagem, legenda, x, y, cor):

    if imagem.dtype.name != 'uint8':
        imagem = double_para_uint8(imagem)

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

def min_max_media(imagem):

    img_min = np.min(imagem)
    img_max = np.max(imagem)
    img_media = np.mean(imagem)

    return img_min, img_max, img_media

def print_cabecalho():

    print(f'Largura | Altura | Total de Pixels | Intensidade Mínima | Intensidade Máxima | Intensidade Média')

def print_medidas(imagem):

    altura, largura = imagem.shape
    total = altura * largura

    img_min, img_max, img_media = min_max_media(imagem)

    if imagem.dtype.name == 'uint8':
        print(f'{largura:<7} | {altura:<6} | {total:<15} | {img_min:<18} | {img_max:<18} | {img_media:<17.1f}')
    else:
        print(f'{largura:<7} | {altura:<6} | {total:<15} | {img_min:<18.3f} | {img_max:<18.3f} | {img_media:<17.3f}')

def double_para_uint8(imagem):

    return np.round(np.clip(imagem, 0.0, 1.0) * 255).astype(np.uint8)

def uint8_para_double(imagem):

    return imagem.astype(np.float32) / 255.0

def imprimir_matriz(matriz, titulo):

    print(f'\n{titulo}:\n')
    print(' ' + np.array2string(matriz, precision=4, 
        suppress_small=True, sign='+', separator=' '
        ).replace('[', '|'
        ).replace(']', '|')[1:-1] + ' ')

def h_concat(lista_imagens):

    barra_vertical = np.full((lista_imagens[0].shape[0], 4, 1), 255, dtype=np.uint8)
    
    nova_lista = [lista_imagens[0]]

    for i in range(1, len(lista_imagens)):
        nova_lista.extend([barra_vertical, lista_imagens[i]])

    return cv2.hconcat(nova_lista)

if __name__ == '__main__':

    # leitura da imagem
    imagem_original = uint8_para_double(carregar_imagem(caminho_imagem))

    # obtenção das medidas
    altura, largura = imagem_original.shape
    num_pixels = altura * largura
    img_min, img_max, img_media = min_max_media(imagem_original)

    # imprimir medidas
    print_cabecalho()
    print_medidas(imagem_original)

    # definicao do kernel de média
    kernel_media = np.array([
        [1,  1,  1],
        [1,  1,  1],
        [1,  1,  1]
    ], dtype=np.float32) * (1/9)

    # imprimir kernel
    imprimir_matriz(kernel_media, 'Kernel de Média')

    # verificar soma dos valores do kernel
    print(f'\nSomatório dos valores do kernel de média = {np.sum(kernel_media)}.')

    # aplicação do kernel na imagem
    imagem_media = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_media)

    # preparação das imagens
    legenda_original = legendar_imagem(imagem_original, 'Original', 200, 64, 0)
    legenda_media = legendar_imagem(imagem_media, 'Aplicação do Kernel de Média', 200, 64, 0)
    combinado_media = h_concat([legenda_original, legenda_media])
    cv2.imwrite(caminho_media, combinado_media, formato_salvamento)
