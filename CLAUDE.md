# Reglas del proyecto: Neural-Network Image Segmentation

Proyecto escolar del curso Programming for Data Analytics: segmentación de vesícula biliar con U-Net ([UNET.ipynb](UNET.ipynb)) y SegNet ([SEGNET.ipynb](SEGNET.ipynb)) en Google Colab.

## Regla principal

**Solo se programa con conceptos vistos en clase.** Son los de la lista de abajo.

Cualquier concepto, librería, función o técnica que no esté en la lista necesita **autorización previa del usuario antes de implementarlo**. Antes de escribir código:

1. Explica qué concepto nuevo haría falta y por qué.
2. Propón, si existe, una alternativa que use solo conceptos de clase.
3. Espera la respuesta. No lo implementes "de prueba" ni dejes una versión a medias.

Si hay duda sobre si algo cuenta como visto en clase, se trata como **no visto** y se pregunta.

Cuando el usuario autorice un concepto nuevo, añádelo a la sección "Conceptos autorizados después" con la fecha.

## Conceptos vistos en clase (permitidos)

### Python básico
- Variables, listas, diccionarios, strings, `print`, f-strings
- `for`, `if` / `elif` / `else`, `range`, `enumerate`, `zip`, `len`, `sum`, `min`, `max`, `sorted`
- Funciones con `def` y `return`
- Clases solo para definir modelos y datasets de PyTorch (herencia de `nn.Module` y `Dataset`, `__init__`, `forward`, `__len__`, `__getitem__`)
- Comprensiones de lista sencillas, como en los notebooks (`[c for c in ... if ...]`)
- `os.chdir`, `pathlib.Path` (`iterdir`, `glob`, `exists`, `mkdir`, operador `/`)
- `google.colab.drive.mount`

### NumPy
- `np.array`, `np.zeros`, `np.expand_dims`, `.astype`, `np.float32`, `np.uint8`
- Indexación, comparaciones (`mask > 127`), `.mean()`, `.std()`, `.sum()`, `.min()`, `.max()`, `.squeeze()`

### Pandas
- `read_csv`, `read_excel`, `DataFrame`, `Series`
- `head`, `tail`, `info`, `describe`, `shape`, `columns`, `value_counts`, `select_dtypes`
- `isnull` / `isna`, `dropna`, `fillna`, `duplicated`, `drop_duplicates`, `drop`, `astype`, `copy`, `reset_index`
- `loc`, `iloc`, filtros con condiciones, `sort_values`, `groupby`, `pivot_table`, `crosstab`, `merge`, `cut`, `map`, `corr`

### Visualización
- Matplotlib: `figure`, `subplot`, `subplots`, `plot`, `scatter`, `imshow`, `colorbar`, `title`, `suptitle`, `xlabel`, `ylabel`, `legend`, `axis`, `xticks`, `xlim`, `ylim`, `grid`, `tight_layout`, `show`
- Seaborn: `displot`, `kdeplot`, `countplot`, `scatterplot`, `lineplot`, `relplot`, `lmplot`, `pairplot`, `heatmap`

### Scikit-learn y statsmodels
- `train_test_split`, `LinearRegression`, `LogisticRegression`, `RandomForestClassifier`
- Métricas: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `ConfusionMatrixDisplay`, `classification_report`
- statsmodels: `OLS`, `Logit`, `add_constant`, `summary`

### OpenCV (como en los notebooks del proyecto)
- `cv2.imread` (con `IMREAD_GRAYSCALE`), `cv2.imwrite`, `cv2.resize` (con `INTER_NEAREST` para máscaras)
- `cv2.cvtColor` (`COLOR_GRAY2RGB`), `cv2.findContours` (`RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE`), `cv2.drawContours`

### PyTorch (como en los notebooks del proyecto)
- Tensores: `torch.tensor`, `torch.float32`, `torch.cat`, `torch.sigmoid`, `torch.unique`, `.to(device)`, `.view`, `.cpu()`, `.numpy()`, `.item()`
- Datos: `Dataset`, `DataLoader`, `random_split`, `torch.Generator().manual_seed`
- Capas: `nn.Module`, `nn.Sequential`, `nn.Conv2d`, `nn.ReLU`, `nn.MaxPool2d` (también con `return_indices=True`), `nn.MaxUnpool2d`, `nn.ConvTranspose2d`
- Entrenamiento: `nn.BCEWithLogitsLoss`, `optim.Adam`, `zero_grad`, `backward`, `step`, `model.train()`, `model.eval()`, `torch.no_grad()`
- Dispositivo y guardado: `torch.device`, `torch.cuda.is_available`, `torch.save`, `torch.load`, `load_state_dict`, `state_dict`
- Métricas propias del proyecto: Dice, IoU, pérdida combinada BCE + Dice

## Requieren autorización (ejemplos)

Estos ejemplos **no** están permitidos sin preguntar primero:

- Capas o técnicas nuevas: `BatchNorm2d`, `Dropout`, data augmentation, transfer learning o modelos preentrenados
- Schedulers del learning rate, early stopping, otros optimizadores o funciones de pérdida
- Validación cruzada, `GroupShuffleSplit` o cualquier otra forma de dividir los datos
- `StandardScaler`, `Pipeline`, búsqueda de hiperparámetros (`GridSearchCV`)
- Librerías nuevas: `albumentations`, `torchvision`, `segmentation_models_pytorch`, `tqdm`, `scikit-image`, etc.
- Python avanzado: `lambda`, decoradores, generadores, `try` / `except`, type hints, clases fuera de los modelos y datasets de PyTorch
- Pasar el código de los notebooks a archivos `.py` o paquetes

## Estilo

- El código se queda en notebooks `.ipynb` que se ejecutan en Google Colab, de arriba abajo.
- Código simple y comentado, al nivel de lo visto en clase, para que el usuario pueda explicarlo.
- Cada resultado importante lleva una celda de texto que lo interpreta.
- Cuando se cambie algo en U-Net, se hace el mismo cambio en SegNet para que la comparación sea justa (y al revés).

## Conceptos autorizados después

- 2026-11-29: `cv2.IMREAD_UNCHANGED` para leer las imágenes TIFF de 16 bits (HU) del dataset de pulmones.
