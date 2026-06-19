import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# carregando os dados
def carregarDados(nomeDoarquivo):
 
    dados = None
    try:
        dados = pd.read_csv(nomeDoarquivo, sep=",")

    except:
        print("Erro na carga de dados")

    return dados

# preparando os dados
def preparaDados(dados):

    print(dados.info())
# faz uma cópia dos dados para não alterar os originais
    dados = dados.copy()

    dados = dados.drop_duplicates()

    dados.dropna(inplace=True)

    print(dados.info())
    return dados

def classificarcustos(dados):
    mediana = dados['charges'].median()
    dados['Faixa de Custos'] = np.where(dados['charges'] > mediana, 1, 0)

    print(f"Mediana de charges: R$ {mediana:.2f}")
    print("Distribuição de Faixas de Custos (0 = Baixo, 1 = Alto):")
    print(dados['Faixa de Custos'].value_counts())
    return dados
   
def graficodecustos(dados):
   
    dados['Sexo'] = dados['sex'].map({0: 'Feminino', 1: 'Masculino'})
    dados['Fumante'] = dados['smoker'].map({0: 'Não Fumante', 1: 'Fumante'})
    dados['Tem Filhos'] = dados['children'].apply(lambda x: 'Com filhos' if x > 0 else 'Sem filhos')

    
    dados['Faixa de Idade'] = pd.cut(dados['age'],
                                  bins=[0, 20, 30, 40, 50, 60, 100],
                                  labels=['0-20', '21-30', '31-40', '41-50', '51-60', '61-70'])

    
    dados['BMI'] = pd.cut(dados['bmi'],
                                bins=[0, 18.5, 24.9, 29.9, 34.9, 100],
                                labels=['Abaixo do Peso', 'Normal', 'Sobrepeso', 'ObesidadeI', 'ObesidadeII'])

    # agrupei os dados para calcular tipos de clientes que pagam mais
    grupos = {
        'Sexo': dados.groupby('Sexo')['charges'].mean(),
        'Fumante': dados.groupby('Fumante')['charges'].mean(),
        'Filhos': dados.groupby('Tem Filhos')['charges'].mean(),
        'IMC': dados.groupby('BMI')['charges'].mean(),
        'Idade': dados.groupby('Faixa de Idade')['charges'].mean()
    }

   
    pd.DataFrame(grupos).plot.bar(rot=0, figsize=(11, 6), colormap='viridis')
    plt.title('Média de Custos por Categoria')
    plt.ylabel('Valores Charges')
    plt.tight_layout()
    plt.show()

# transforma tipos de dados em numérico
    le = LabelEncoder()
    dados['region'] = le.fit_transform(dados['region'])

    dados['smoker'] = dados['smoker'].map({'yes': 1, 'no': 0})
    dados['sex'] = dados['sex'].map({'female': 0, 'male': 1})
    
# informações de linhas e colunas
    print(dados.shape)

# mostra as primeiras linhas do dataset
    print(dados.head())

    print(dados.info())

    return dados

def exibirGraficoBarras(dados):
    sexcounts = dados['sex'].value_counts()
    lb = ['Feminino', 'Masculino']
    vl = [sexcounts.get(0, 0), sexcounts.get(1, 0)] 
    colors = ['tab:pink', 'tab:blue']

    plt.bar(lb, vl, color=colors)
    plt.ylabel('Quantidade')
    plt.xlabel('Sexo')
    plt.title('Distribuição Por Sexo')
    plt.show()

    smokercounts = dados['smoker'].value_counts()
    lb = ['Fumantes', 'Não Fumantes']
    vl = [smokercounts.get(0, 0), smokercounts.get(1, 0)]
    colors = ['tab:green', 'tab:red']

    plt.bar(lb, vl, color=colors)
    plt.ylabel('Quantidade')
    plt.xlabel('Fumantes')
    plt.title('Classificação Por Tabagismo')
    plt.show()


def gerarBoxplot(dados):
    fig, ax = plt.subplots()
    ax.set_ylabel('boxplot das variáveis do insurance')

    for n, col in enumerate(dados.columns):
        if col in ['bmi']: 
            ax.boxplot(dados[col], positions=[n+1])

    plt.title("Boxplot da Coluna BMI ")
    plt.ylabel("Valores")
    plt.xlabel('BMI')
    plt.show()

    fig, ax = plt.subplots()
    ax.set_ylabel('boxplot das variáveis do insurance')

    for n, col in enumerate(dados.columns):
        if col in ['charges']: 
            ax.boxplot(dados[col], positions=[n+1])

    plt.title("Boxplot da Coluna Charges ")
    plt.ylabel("Valores")
    plt.xlabel('Charges')
    plt.show()

def gerarlimiteIQR(dados, coluna='charges'):
    Q1 = dados[coluna].quantile(0.25)
    Q3 = dados[coluna].quantile(0.75)
    IQR = Q3 - Q1

    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR

    dados[coluna] = np.where(dados[coluna] > limite_superior, limite_superior, dados[coluna])
    dados[coluna] = np.where(dados[coluna] < limite_inferior, limite_inferior, dados[coluna])

    print("Limite Por IQR Aplicado:")
    print(f"Inferior: R$ {limite_inferior:.2f}")
    print(f"Superior: R$ {limite_superior:.2f}")
    return dados


def gerarlimiteIQR2(dados, coluna='bmi'):
    Q1 = dados[coluna].quantile(0.25)
    Q3 = dados[coluna].quantile(0.75)
    IQR = Q3 - Q1

    limite_inferior = Q1 - 1.5  * IQR
    limite_superior = Q3 + 1.5 * IQR

    dados[coluna] = np.where(dados[coluna] > limite_superior, limite_superior, dados[coluna])
    dados[coluna] = np.where(dados[coluna] < limite_inferior, limite_inferior, dados[coluna])

    print("Limite Por IQR2 Aplicado:")
    print(f"Inferior: R$ {limite_inferior:.2f}")
    print(f"Superior: R$ {limite_superior:.2f}")
    return dados

def boxplot_charges(dados):
    plt.boxplot(dados['charges'])
    plt.title('Boxplot da Coluna Charges (Após Limite)')
    plt.ylabel('Valores')
    plt.xlabel('Charges')
    plt.show()

def boxplot_bmi(dados):
    plt.boxplot(dados['bmi'])
    plt.title('Boxplot da Coluna BMI (Após Limite)')
    plt.ylabel('Valores')
    plt.xlabel('BMI')
    plt.show()

def visualizarDados(dados):

    bins = [0, 20, 30, 40, 50, 60, 70]
    labels = ['0-20','21-30','31-40','41-50','51-60','61-70']

    pd.cut(dados['age'], bins=bins, labels=labels, right=True).value_counts().sort_index().plot(
    kind='bar', color='blue')

    plt.title('Distribuição Por Idade')
    plt.xticks(rotation=0)
    plt.ylabel("Quantidade")
    plt.xlabel('Idade')
    plt.show()

    dados['children'].hist(color='blue')
    plt.title("Distribuição Das Crianças")
    plt.ylabel("Quantidade")
    plt.xlabel('Crianças')
    plt.show()
   
   
# exibir gráfico de barras de modo group by pelo pandas
    exibirGraficoBarras(dados)

    gerarBoxplot(dados)

    dados = gerarlimiteIQR(dados)

    boxplot_charges(dados)

    dados = gerarlimiteIQR2(dados)

    boxplot_bmi(dados)


def separarDados(dados):
    print("Separar os dados de treino e teste")

# separando o objetivo de estratificação [0,1] -- lista 70% e 30%
    Y = dados["Faixa de Custos"] 
    X = dados.drop(['charges', 'Faixa de Custos'],axis=1) 

#dadosTreino, dadosTeste = train_test_split(dados, test_size=0.3, train_size=0.7, stratify=Y)
    x_train, x_test, y_train, y_test = train_test_split(X, Y, 
                                                        test_size=0.3,
                                                        train_size=0.7, 
                                                        shuffle=True, 
                                                        random_state=42
                                                        )

    return x_train, x_test, y_train, y_test


NOMEARQUIVO = "insurance.csv"

# carregar o conjunto de dados para tratamento
dados = carregarDados(NOMEARQUIVO)

if dados is not None:

    dados = preparaDados(dados)

    dados = classificarcustos(dados)

    graficodecustos(dados)

    visualizarDados(dados) 

    
    x_train, x_test, y_train, y_test = separarDados(dados)
 
    print("contagem de Faixa de Custos:")
    print(y_train.value_counts())

    print("contagem de Faixa de Custos:")
    print(y_test.value_counts())

    print('==========================================================================')
    print('x_train')
    print(x_train)
    print('==========================================================================')
    print('x_test')
    print(x_test)
    print('==========================================================================')
    print('y_train')
    print(y_train)
    print('==========================================================================')
    print('y_test')
    print(y_test)

    print(x_train, x_test, y_train, y_test)


    