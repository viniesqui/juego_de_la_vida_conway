# Juego de la vida

Implementacion del juego de la vida de Conway usando progrmacion orientada 
a objetos en Python. Con el proposito de analizar las diferencias en eficiencia 
entre una implementacion secuencial y una paralela. 


## Como correr? 
python main.py 

esto ejecuta 3 funciones. 
1. El glider, para ver visualmente como empieza el juego 
![Glider](fotos/glider.png)
2. La animate game, que muestra el juego en accion
![Animate1](fotos/animate1.png)
![Animate2](fotos/animate2.png)
3. El bencharking, que corre diferentes tamaños en paralelo y en secuencial 

## Resultados benchmarking
![Bechmark](fotos/benchmarking.png)
El algoritmo paralelo se vuelve mas eficiente a partir de los 
1024 cuadrantes. 
Al principio es mas lento el paralelo por el overhead 
pero eventualmente deberia mejorar, probablemente mi implementacion paralela no este muy buena 
Especialemente por el lock de python. 



