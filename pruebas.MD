probar con misma cantidad de batch size

32 en 4 y uno en 128

pruebas en notebook sin eval y comparacion justa (tambien con uso de gpu)

que no se especifique cuantos workers van a ser, simplemente que automaticamente se distribuya el tamaño, es posible?

mini-batches


Sugerencia de Refactorización: Añade un ciclo de evaluación en el servidor.

Después de un número determinado de épocas de entrenamiento, el servidor puede pausar el proceso de actualización.
Carga el conjunto de datos de prueba de CIFAR-10 (que no fue usado por los workers).
Ejecuta una función evaluate() con el global_model actual sobre el conjunto de datos de prueba.
Registra la precisión (accuracy) y la pérdida (loss) de la validación. Esto te dará una medida real del progreso.


En resumen, beta le permite a la red aprender qué tan "exigente" debe ser cada neurona para activarse.