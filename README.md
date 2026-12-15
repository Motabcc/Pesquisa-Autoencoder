Pesquisa Autoencoder


Análise de Autoencoders e Funcionamento de Código
Data: 25 de outubro de 2025
 Seção 1: O que são Autoencoders?
1.1 Definição
Um Autoencoder  é um tipo de rede neural artificial muito utilizada para aprender representações eficientes de dados, tipicamente para fins de redução de dimensionalidade ou feature learning.
Eles pertencem à categoria de aprendizado não supervisionado, o que significa que não requerem dados rotulados para o treinamento. O objetivo de um autoencoder é aprender a comprimir os dados de entrada em uma representação do encoding e em seguida, reconstruir a entrada original a partir dessa representação comprimida, com a menor perda de informação possível.
1.2 Arquitetura e Funcionamento
A arquitetura de um autoencoder é composta por duas partes principais:
1.	Encoder (Codificador): Esta parte da rede recebe os dados de entrada e os comprime em uma representação de dimensão menor, chamada de espaço latente ou bottleneck.
2.	Decoder (Decodificador): Esta parte da rede recebe a representação comprimida do espaço latente e tenta reconstruir os dados de entrada originais. 
1.3 Processo de Treinamento
O objetivo do treinamento é fazer com que a saída reconstruída seja o mais semelhante possível à entrada original.
Para isso, a rede é otimizada para minimizar o loss function . A escolha da função de perda depende do tipo de dados de entrada:
•	Mean Squared Error (MSE): Usado para dados de entrada que são valores contínuos (como os dados do seu código).
•	Binary Cross-Entropy: Usado quando os valores de entrada são binários ou representam probabilidades.
Se a rede conseguir reconstruir a entrada, isso significa que a representação no espaço latente  capturou com sucesso as informações mais importantes e essenciais dos dados originais.
1.4 Principais Aplicações
1.	Redução de Dimensionalidade: O encoder  neste caso foi usado para transformar dados de alta dimensão em representações de baixa dimensão, como feito no  código de 20 para 8.
2.	Remoção de Ruído : Treinar a rede para receber uma entrada com ruído e reconstruir a versão limpa.
3.	Detecção de Anomalias: Uma rede treinada em dados normais terá um alto erro de reconstrução ao ser alimentada com um dado anômalo.
4.	Modelos Generativos: Variações que permitem gerar dados novos e realistas.

Seção 2: Análise do Funcionamento do Código
O código implementa um autoencoder simples usando PyTorch para aprender uma representação comprimida de um conjunto de dados tabular sintético.
2.1 Bibliotecas Utilizadas
•	PyTorch (torch, nn, optim, utils.data): É a biblioteca principal usada para construir a arquitetura da rede neural (nn.Module), definir a função de perda  com (nn.MSELoss), o otimizador (optim.Adam) e preparar os dados para o treinamento (DataLoader, TensorDataset).
•	Scikit-learn (sklearn): Usada para tarefas auxiliares de machine learning:
o	make_classification: Para gerar um conjunto de dados sintético.
o	StandardScaler: Normaliza os dados de entrada.
2.2 Pré-processamento e Preparação dos Dados
1.	Geração de Dados: make_classification(n_samples=1000, n_features=20, ...) cria 1.000 amostras (linhas) de dados, cada uma com 20 características (colunas). O  y_dados é criado como rótulo de classificação, no entanto ele é ignorado no restante do processo, porque o autoencoder é do tipo não supervisionado.
2.	Normalização: StandardScaler é usado para escalar os dados (x_dados_nivelados). Isso transforma as características para que tenham média zero e desvio padrão 1 para a manter a estabilidade e eficiência do treinamento.
3.	Criação do Dataset (PyTorch): A linha dataset_obj = TensorDataset(dados_tensor_completo, dados_tensor_completo) é a lógica do autoencoder.
o	TensorDataset vai esperar inputs e targets.
o	Ao passar o mesmo tensor (dados_tensor_completo) para ambos os argumentos,  estamos dizendo ao modelo: "sua entrada é X e seu objetivo (alvo) é reconstruir X".
4.	DataLoader: DataLoader(..., batch_size=32, shuffle=True) organiza os dados em lotes de 32 amostras e embaralha a ordem a cada “época” para conseguir um treinamento robusto.
2.3 Arquitetura do Modelo (class Autoencoder)
O modelo é definido como uma classe que herda de nn.Module.
•	Encoder (self.encoder):
o	nn.Linear(in_features=20, out_features=12): Recebe as 20 características originais e as comprime para 12.
o	nn.ReLU(): Função de ativação não-linear.
o	nn.Linear(in_features=12, out_features=8): Comprime ainda mais, de 12 para 8.
o	Resultado: O bottleneck do modelo tem dimensão 8.
•	Decoder (self.decoder):
o	Possui uma arquitetura espelhada em relação ao encoder.
o	nn.Linear(in_features=8, out_features=12): Começa a descompressão, de 8 para 12 características.
o	nn.ReLU(): Função de ativação.
o	nn.Linear(in_features=12, out_features=20): Reconstrói as 20 características originais.
o	Nota: A saída final é sem ReLU, o que é apropriado para regressão, já que o modelo está tentando recriar os valores contínuos da entrada, e não classificá-los.
•	Método forward(self, x):
o	Define o fluxo dos dados:
1.	A entrada x passa pelo self.encoder (sendo comprimida para 8 características).
2.	O resultado (comprimido) passa pelo self.decoder (sendo expandido de volta para 20).
3.	A função retorna a saída reconstruída.
2.4 Treinamento
1.	Critério (Função de Perda): criterio = nn.MSELoss()  Conforme explicado na Seção 1, esta é a métrica ideal para esta tarefa. O MSE vai calcular a média das diferenças ao quadrado entre os pixels da entrada original (targets_batch) e os pixels da saída reconstruída (outputs).
2.	Otimizador: otimizador = optim.Adam(...) é escolhido. É um otimizador eficiente e popular que ajusta a taxa de aprendizado automaticamente.
3.	Loop de Treinamento:
o	O código itera por 20 épocas (com passagens completas pelo dataset).
o	Dentro de cada época, ele itera por cada batch  de dados.
o	outputs = modelo(inputs_batch): Realiza o forward pass (passa os dados pelo encoder e decoder).
o	loss = criterio(outputs, targets_batch): Calcula o erro de reconstrução.
o	otimizador.zero_grad(), loss.backward(), otimizador.step(): Executam o processo de backpropagation, calculando como cada peso da rede contribuiu para o erro e ajustando-os para minimizar esse erro.
2.5 Verificação
•	O bloco final serve para testar a qualidade do modelo treinado.
•	modelo.eval() e torch.no_grad() são comandos para desativar cálculos de gradiente e camadas específicas de treino durante a inferência.
•	Ele pega a primeira amostra dos dados (primeira_imagem_original) e a passa pelo modelo.
•	Ao imprimir os 5 primeiros valores do vetor original e do vetor reconstruído, o código permite uma comparação visual. O objetivo é que os valores de "Original" e  o "Reconstruído" sejam muito próximo que indica que o modelo aprendeu com sucesso a comprimir e descomprimir os dados sem grande perda de informação.

## Como rodar

```bash
python -m venv .venv
source .venv/bin/activate      # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python autoencoder.py
```

O script gera um conjunto de dados sintético (1.000 amostras, 20 atributos), treina o autoencoder para comprimir cada amostra em 8 valores e reconstruí-la, e mostra o erro de reconstrução durante o treino.
