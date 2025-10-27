
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
#dados
x_dados, y_dados = make_classification(n_samples=1000, n_features=20, random_state=42)

nivelador = StandardScaler()
x_dados_nivelados = nivelador.fit_transform(x_dados)

dados_tensor_completo = torch.tensor(x_dados_nivelados, dtype=torch.float32)
dataset_obj = TensorDataset(dados_tensor_completo, dados_tensor_completo)
trainer = DataLoader(dataset=dataset_obj, batch_size=32, shuffle=True)

#modelo
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(in_features=20, out_features=12),
            nn.ReLU(),
            nn.Linear(in_features=12, out_features=8) 
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(in_features=8, out_features=12),
            nn.ReLU(),
            nn.Linear(in_features=12, out_features=20)
        )
        
    def forward(self, x):
        comprimido = self.encoder(x)
        reconstruido = self.decoder(comprimido)
        return reconstruido

modelo = Autoencoder()
print("Modelo foi criado.")

#treinamento
criterio = nn.MSELoss()
otimizador = optim.Adam(modelo.parameters(), lr=0.001)
num_epochs = 20 

for epoch in range(num_epochs):
    for (inputs_batch, targets_batch) in trainer:
        outputs = modelo(inputs_batch)
        loss = criterio(outputs, targets_batch)
        
        otimizador.zero_grad()
        loss.backward()
        otimizador.step()
        
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

print("Treinamento concluído!")

#verifica
primeira_imagem_original = dados_tensor_completo[0]
modelo.eval()
with torch.no_grad():
    primeira_imagem_reconstruida = modelo(primeira_imagem_original)
print("Original (5 primeiros valores):")
print(primeira_imagem_original.numpy()[:5])
print("Reconstruído (5 primeiros valores):")
print(primeira_imagem_reconstruida.numpy()[:5])