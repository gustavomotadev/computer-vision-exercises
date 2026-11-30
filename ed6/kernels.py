import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

caminho_imagem = 'original.jpg'
caminho_media = 'media__.jpg'
caminho_gauss1 = 'gauss_sigma1__.jpg'
caminho_gauss1_3d = 'gauss_sigma1_3d__.jpg'
caminho_gauss1_aplicado = 'gauss_sigma1_aplicado__.jpg'
caminho_gauss123 = 'gauss_sigmas__.jpg'
caminho_media2 = 'media_gauss__.jpg'
caminho_gauss_3_08 = 'gauss_3_08__.jpg'
caminho_gauss_08_3 = 'gauss_08_3__.jpg'
caminho_gauss_aniso = 'gauss_nao_isotropico__.jpg'
caminho_gauss3 = 'gauss_sigma3__.jpg'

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

def v_concat(lista_imagens):

    barra_horizontal = np.full((4, lista_imagens[0].shape[1], 1), 255, dtype=np.uint8)
    
    nova_lista = [lista_imagens[0]]

    for i in range(1, len(lista_imagens)):
        nova_lista.extend([barra_horizontal, lista_imagens[i]])

    return cv2.vconcat(nova_lista)

def hv_concat(imagens):

    linhas_concat = []

    for l in imagens:
        linhas_concat.append(h_concat(l))

    return v_concat(linhas_concat)

def gaussiana(u, v, sigma_u, sigma_v):
    return (1/(2*math.pi*sigma_u*sigma_v))*math.exp(-0.5*(((u*u)/(sigma_u*sigma_u)) + ((v*v)/(sigma_v*sigma_v))))

def gerar_gaussiana(sigma_u, sigma_v):

    def nova_gaussiana(u, v):
        return gaussiana(u, v, sigma_u, sigma_v)

    return nova_gaussiana
    
def dimensao_kernel_gaussiano(sigma_u, sigma_v):
    return (2*math.ceil(3*sigma_u))+1, (2*math.ceil(3*sigma_v))+1

def gerar_kernel_gaussiano(sigma_u, sigma_v):

    largura, altura = dimensao_kernel_gaussiano(sigma_u, sigma_v)

    lista_kernel = []

    for v in [n - (altura//2) for n in range(altura)]:

        linha = []

        for u in [n - (largura//2) for n in range(largura)]:

            linha.append(gaussiana(u, v, sigma_u, sigma_v))

        lista_kernel.append(linha)

    return np.array(lista_kernel, dtype=np.float32)

def normalizar_kernel(kernel):

    return kernel / np.sum(kernel)

def gerar_kernel_gaussiano_normalizado(sigma_u, sigma_v):

    return normalizar_kernel(gerar_kernel_gaussiano(sigma_u, sigma_v))

def salvar_heatmap_kernel(kernel, titulo, nome_arquivo):

    linhas, colunas = kernel.shape
    maximo_absoluto = np.max(np.abs(kernel))
    argumentos = {"vmin": -maximo_absoluto, "vmax": maximo_absoluto} if maximo_absoluto > 0 else {}

    fig, ax = plt.subplots(figsize=(max(4, colunas * 1.1), max(4, linhas * 1.1)))
    im = ax.imshow(kernel, cmap='seismic', **argumentos)

    ax.set_xticks(np.arange(colunas))
    ax.set_yticks(np.arange(linhas))
    ax.set_xlabel("Coluna (u)")
    ax.set_ylabel("Linha (v)")
    ax.set_title(titulo)

    limiar = maximo_absoluto * 0.5
    for l in range(linhas):
        for c in range(colunas):
            val = kernel[l, c]
            label = f"{val:.4f}"
            text_color = "white" if abs(val) > limiar else "black"
            ax.text(c, l, label, ha="center", va="center", color=text_color, fontsize=10)

    fig.colorbar(im, ax=ax, fraction=(linhas/colunas)*0.041, pad=(linhas/colunas)*0.025)
    fig.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches="tight", pad_inches=0.2, pil_kwargs={'quality': 98})
    plt.close(fig)

def salvar_superficie_3d(funcao, x_min, x_max, y_min, y_max, titulo, nome_arquivo, resolucao=100):

    valores_x = np.linspace(x_min, x_max, resolucao)
    valores_y = np.linspace(y_min, y_max, resolucao)

    grade_x, grade_y = np.meshgrid(valores_x, valores_y)

    grade_z = np.array(
        [[funcao(grade_x[l, c], grade_y[l, c]) for c in range(resolucao)] for l in range(resolucao)],
        dtype=np.float32,
    )
        
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    superficie = ax.plot_surface(
        grade_x,
        grade_y,
        grade_z,
        cmap='plasma',
        edgecolor="none",
        antialiased=True,
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(titulo)

    fig.colorbar(superficie, ax=ax, shrink=0.6, aspect=12, pad=0.1)
    fig.tight_layout()
    plt.savefig(nome_arquivo, bbox_inches="tight", pad_inches=0.2, pil_kwargs={'quality': 98})
    plt.close(fig)

def salvar_gaussiana_3d(sigma_u, sigma_v, titulo, nome_arquivo, resolucao=100):

    func_gaussiana = gerar_gaussiana(sigma_u, sigma_v)
    largura, altura = dimensao_kernel_gaussiano(sigma_u, sigma_v)
    u_min = -(largura//2)
    u_max = u_min + largura - 1
    v_min = -(altura//2)
    v_max = v_min + altura - 1

    salvar_superficie_3d(func_gaussiana, u_min, u_max, v_min, v_max, titulo, nome_arquivo, resolucao)

def obter_linha_central(matriz):

    indice_linha_central = matriz.shape[0] // 2
    return matriz[indice_linha_central, :]

def obter_coluna_central(matriz):

    indice_coluna_central = matriz.shape[1] // 2
    return matriz[:, indice_coluna_central]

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
    legenda_media = legendar_imagem(imagem_media, 'Kernel de Média', 200, 64, 0)
    combinado_media = h_concat([legenda_original, legenda_media])
    cv2.imwrite(caminho_media, combinado_media, formato_salvamento)

    # construção do kernel gaussiano isotrópico
    kernel_gauss1 = gerar_kernel_gaussiano_normalizado(1, 1)

    # impressão do kernel e da soma dos seus valores
    imprimir_matriz(kernel_gauss1, 'Kernel Gaussiano (sigma = 1)')
    print(f'\nSomatório dos valores do kernel gaussiano (sigma 1) = {np.sum(kernel_media)}.')

    # representação gráfica 2D do kernel
    salvar_heatmap_kernel(kernel_gauss1, 'Kernel Gaussiano (sigma = 1)', caminho_gauss1)

    # representação 3D da superfície gaussiana
    salvar_gaussiana_3d(1, 1, 'Superfície Gaussiana (sigma = 1)', caminho_gauss1_3d)

    # aplicação do kernel gaussiano à imagem
    imagem_gauss1 = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_gauss1)

    # preparação da imagem
    legenda_gauss1 = legendar_imagem(imagem_gauss1, 'Kernel Gauss (sigma = 1)', 200, 64, 0)
    combinado_gauss1 = h_concat([legenda_original, legenda_gauss1])
    cv2.imwrite(caminho_gauss1_aplicado, combinado_gauss1, formato_salvamento)

    # geração de kernels gaussianos com sigmas maiores
    sigma2 = 3
    sigma3 = 6
    kernel_gauss2 = gerar_kernel_gaussiano_normalizado(sigma2, sigma2)
    kernel_gauss3 = gerar_kernel_gaussiano_normalizado(sigma3, sigma3)

    # aplicação dos kernels
    imagem_gauss2 = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_gauss2)
    imagem_gauss3 = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_gauss3)

    # preparação das imagens
    legenda_gauss2 = legendar_imagem(imagem_gauss2, f'Kernel Gauss (sigma = {sigma2})', 200, 64, 0)
    legenda_gauss3 = legendar_imagem(imagem_gauss3, f'Kernel Gauss (sigma = {sigma3})', 200, 64, 0)
    combinado_gauss123 = hv_concat([[combinado_gauss1], [legenda_gauss2, legenda_gauss3]])
    cv2.imwrite(caminho_gauss123, combinado_gauss123, formato_salvamento)

    # criação de kernel de média com mesma dimensão do gaussiano
    largura_k, altura_k = dimensao_kernel_gaussiano(3, 3)
    kernel_media2 = normalizar_kernel(np.array([[1 for i in range(largura_k)] for j in range(altura_k)], np.float32))

    # aplicar kernel de média
    imagem_media2 = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_media2)

    # preparar imagens
    legenda_media2 = legendar_imagem(imagem_media2, f'Kernel Média (largura = {largura_k})', 200, 64, 0)
    combinado_media2 = h_concat([legenda_original, legenda_media2, legenda_gauss2])
    cv2.imwrite(caminho_media2, combinado_media2, formato_salvamento)

    # gerar kernels gaussianos não isotrópicos
    kernel_gauss_3_08 = gerar_kernel_gaussiano_normalizado(3, 0.8)
    kernel_gauss_08_3 = gerar_kernel_gaussiano_normalizado(0.8, 3)

    # apresentar representações gráficas dos kernels
    salvar_heatmap_kernel(kernel_gauss_3_08, 'Kernel Gaussiano (sigma_u = 3) (sigma_v = 0.8)', caminho_gauss_3_08)
    salvar_heatmap_kernel(kernel_gauss_08_3, 'Kernel Gaussiano (sigma_u = 0.8) (sigma_v = 3)', caminho_gauss_08_3)

    # aplicação dos kernels
    imagem_gauss_3_08 = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_gauss_3_08)
    imagem_gauss_08_3 = cv2.filter2D(imagem_original, ddepth=cv2.CV_32F, kernel=kernel_gauss_08_3)

    # preparação imagens
    legenda_gauss_3_08 = legendar_imagem(imagem_gauss_3_08, 'Gauss (sigma: u = 3; v = 0.8)', 200, 64, 0)
    legenda_gauss_08_3 = legendar_imagem(imagem_gauss_08_3, 'Gauss (sigma: u = 0.8; v = 3)', 200, 64, 0)
    combinado_gauss_aniso = hv_concat([[legenda_original, legenda_gauss2], [legenda_gauss_3_08, legenda_gauss_08_3]])
    cv2.imwrite(caminho_gauss_aniso, combinado_gauss_aniso, formato_salvamento)

    # salvar kernel gauss sigma = 3
    salvar_heatmap_kernel(kernel_gauss2, 'Kernel Gaussiano (sigma = 3)', caminho_gauss3)
