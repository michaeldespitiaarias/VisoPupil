"""Spanish interface text for VisoPupil (see i18n.py).

Keys are the English text exactly as the source writes it. Entries that
format values keep the same {placeholders}. PATTERNS translate messages
built at run time; their captured groups (column names, counts) pass
through unchanged.
"""

STRINGS = {
    "Optional. The measures that answer the hypothesis, declared before looking at the results. The Benjamini-Hochberg correction is applied to them separately from the exploratory measures, so that adding exploratory measures does not weaken the correction of the primary ones; the report lists them first.":
        "Opcional. Las medidas que responden a la hipótesis, declaradas antes de ver los resultados. La corrección de Benjamini-Hochberg se les aplica por separado de las medidas exploratorias, de modo que añadir medidas exploratorias no debilita la corrección de las principales; el informe las muestra primero.",
    "When a model cannot be fitted": "Cuando un modelo no puede ajustarse",
    "When the mixed model, or the logistic, Poisson or Cox model, cannot be fitted for a measurement, the measurement is tested with the complete-case test of the design (mixed or repeated-measures ANOVA, paired or independent-groups test) on each subject's mean per cell, and its notes say so. A measurement without variation, or with fewer than three subjects, cannot be tested and is listed with the reason.":
        "Cuando el modelo mixto, o el logístico, de Poisson o de Cox, no puede ajustarse para una medida, la medida se prueba con la prueba de casos completos del diseño (ANOVA mixta o de medidas repetidas, prueba pareada o de grupos independientes) sobre la media de cada sujeto por celda, y sus notas lo indican. Una medida sin variación, o con menos de tres sujetos, no puede probarse y se lista con el motivo.",
    "PRIMARY MEASURES": "MEDIDAS PRINCIPALES",
    "Primary measures": "Medidas principales",
    "Optional. The measures that answer the hypothesis, declared before looking at the results: they are corrected for multiple testing separately from the exploratory ones.":
        "Opcional. Las medidas que responden a la hipótesis, declaradas antes de ver los resultados: se corrigen por comparaciones múltiples por separado de las exploratorias.",
    "The measures appear once a table is loaded.": "Las medidas aparecen cuando se carga una tabla.",
    'Dumbbells':
        'Dumbbells',
    'Dumbbell pairs':
        'Pares del dumbbell',
    'Each pair draws the median of the first metric (open circle) joined to the median of the second (filled circle), per group and condition, or per trial when compared by treatment.':
        'Cada par dibuja la mediana de la primera métrica (círculo abierto) unida a la mediana de la segunda (círculo relleno), por grupo y condición, o por ensayo cuando se compara por tratamiento.',
    'Add pair':
        'Añadir par',
    'Add a dumbbell pair of two different metrics.':
        'Añade un par del dumbbell con dos métricas distintas.',
    'Constriction ratio':
        'Índice de constricción',
    'Time to 50 % constriction (s)':
        'Tiempo hasta el 50 % de la constricción (s)',
    'Time to 90 % constriction (s)':
        'Tiempo hasta el 90 % de la constricción (s)',
    'Constriction velocity (% baseline/s)':
        'Velocidad de constricción (% de la línea base/s)',
    'Constriction area under the curve':
        'Área bajo la curva de la constricción',
    'Recovery (% baseline)':
        'Recuperación (% de la línea base)',
    'Recovery ratio':
        'Índice de recuperación',
    'Recovery slope (% baseline/s)':
        'Pendiente de recuperación (% de la línea base/s)',
    'Early PIPR (% baseline)':
        'PIPR temprano (% de la línea base)',
    'Sustained PIPR (% baseline)':
        'PIPR sostenido (% de la línea base)',
    'Last 10 s before the light (% baseline)':
        'Últimos 10 s antes de la luz (% de la línea base)',
    'Whole-stimulus mean (% baseline)':
        'Media de todo el estímulo (% de la línea base)',
    'Pairwise effects':
        'Efectos por pares',
    'A forest plot of every pairwise comparison of a measurement: the effect size and its confidence interval (for the mixed models, d with the interval adjusted for the comparisons of its family).':
        'Un forest plot de todas las comparaciones por pares de una medida: el tamaño del efecto y su intervalo de confianza (en los modelos mixtos, d con el intervalo ajustado para las comparaciones de su familia).',
    'Every pair':
        'Todos los pares',
    'Compare treatments':
        'Comparar tratamientos',
    'Each against {t}':
        'Cada uno frente a {t}',
    'Every pair of treatments, or each one against a reference (such as control), Holm-corrected together across the lights and trials. The confidence interval of d is adjusted for the same comparisons.':
        'Todos los pares de tratamientos, o cada uno frente a una referencia (como el control), con corrección de Holm conjunta para todas las luces y ensayos. El intervalo de confianza de d se ajusta para las mismas comparaciones.',
    'Every animal enters with the values it has, so one that misses a recording, a valid trial or an outlier is not dropped. One test per factor and interaction, then pairwise comparisons, Holm-corrected. When the trials are compared, each recording also gets its own random intercept, so the treatment is tested between recordings and the trial within them.':
        'Cada animal entra con los valores que tiene, de modo que uno al que le falte una grabación, un ensayo válido o un valor atípico no se excluye. Una prueba por factor e interacción y después comparaciones por pares, con corrección de Holm. Cuando se comparan los ensayos, cada grabación tiene además su propio intercepto aleatorio, de modo que el tratamiento se contrasta entre grabaciones y el ensayo dentro de ellas.',
    'Pupil diameter':
        'Diámetro pupilar',
    'Pupil area':
        'Área pupilar',
    'Reflex measured on':
        'Reflejo medido sobre',
    "Removed, never replaced: within each light × treatment × trial cell holding at least 5 values, a value outside the rule's limits is left empty for that metric of that trial only. When more than 15 % of a cell is flagged, or more than 2 values in a cell of 20 or fewer, nothing is removed from it and the values are only listed.":
        'Se eliminan, nunca se sustituyen: dentro de cada celda luz × tratamiento × ensayo con al menos 5 valores, un valor fuera de los límites de la regla queda vacío solo para esa métrica de ese ensayo. Cuando se marca más del 15 % de una celda, o más de 2 valores en una celda de 20 o menos, no se elimina nada de ella y los valores solo se listan.',
    "Removed, never replaced: within each light × treatment × trial cell of at least 5 values, a value outside Tukey's fences (or a modified Z-score above 3.5) is left empty for that metric of that trial. Screening per trial keeps a real first-light effect from being removed as an outlier. As in Statistical Analysis, when more than 15 % of a cell is flagged, or more than 2 values in a cell of 20 or fewer, nothing is removed from that cell: that many points describe a skewed cell rather than contamination. Every flagged value is listed in outliers.csv, removed or kept, and the untouched values are kept in per_trial_all.csv.":
        'Se eliminan, nunca se sustituyen: dentro de cada celda luz × tratamiento × ensayo con al menos 5 valores, un valor fuera de las vallas de Tukey (o con una Z modificada mayor de 3,5) queda vacío para esa métrica de ese ensayo. Revisar por ensayo evita que un efecto real de la primera luz se elimine como atípico. Como en Statistical Analysis, cuando se marca más del 15 % de una celda, o más de 2 valores en una celda de 20 o menos, no se elimina nada de esa celda: tantos puntos describen una celda asimétrica más que una contaminación. Cada valor marcado figura en outliers.csv, eliminado o conservado, y los valores sin tocar se guardan en per_trial_all.csv.',
    'all':
        'todo',
    "A VisoPupil Station folder (containing raw/ and "
    "videos_manifest.csv), or a folder of them, such as one per batch; "
    "folders recorded with the same protocol are combined. The metadata "
    "table is looked for in the station folder and in the data folder.":
        "Una carpeta de VisoPupil Station (con raw/ y "
        "videos_manifest.csv), o una carpeta que contenga varias, como "
        "una por lote; las carpetas registradas con el mismo protocolo "
        "se combinan. La tabla de metadatos se busca en la carpeta de la "
        "estación y en la carpeta de datos.",
    "Detection confidence, corrections and the temporal filter are the coverage filters the station used to choose between each video's original and CLAHE outputs. They are locked so that VisoPupil applies the same rules; unlocking them is possible, and the report then says they were changed.":
        'La confianza de detección, las correcciones y el filtro temporal son los filtros de cobertura con los que la estación eligió entre la salida original y la CLAHE de cada vídeo. Están bloqueados para que VisoPupil aplique las mismas reglas; se pueden desbloquear, y entonces el informe indica que se cambiaron.',
    "Each trial's pre window, which ends at the light's onset, gives its baseline; its post window, which starts at the offset, gives its recovery. Coverage counts detected frames over a window's full length, so a window cut short by the end of a recording is not complete: the step warns when the last post window ends after the protocol's minimum duration.":
        'La ventana previa de cada ensayo, que termina en el encendido de la luz, da su línea base; la posterior, que empieza en el apagado, su recuperación. La cobertura cuenta los fotogramas detectados sobre la longitud completa de la ventana, así que una ventana cortada por el final de un registro no está completa: el paso avisa cuando la última ventana posterior termina después de la duración mínima del protocolo.',
    'Every raw CSV needs a manifest row whose frame count matches it, and a stimulus time for every trial of the protocol; folders combined must share one protocol; every exclusion must name a recording in the folder and a trial within the protocol. A red line stops the analysis; an amber one names what was left out or falls back to a default, so nothing is dropped silently.':
        'Cada CSV de MEYE necesita una fila en el manifiesto cuyo número de fotogramas coincida, y un tiempo de estímulo para cada ensayo del protocolo; las carpetas combinadas deben compartir un protocolo; cada exclusión debe nombrar un registro de la carpeta y un ensayo dentro del protocolo. Una línea roja detiene el análisis; una ámbar nombra lo que se dejó fuera o lo que recurre a un valor por defecto, así que nada se descarta en silencio.',
    "Frames MEYE is not confident about, blinks, sizes that cannot be a pupil and sudden jumps are removed and interpolated; each of those frames is flagged, so coverage (the share of frames genuinely detected) never counts an interpolated frame. Removing areas far above the dark phase is off by default: a sustained dilation after a light (a drug's effect) is real data.":
        'Los fotogramas de los que MEYE no está seguro, los parpadeos, los tamaños que no pueden ser una pupila y los saltos bruscos se eliminan y se interpolan; cada uno de esos fotogramas queda marcado, así que la cobertura (la proporción de fotogramas realmente detectados) nunca cuenta un fotograma interpolado. Eliminar áreas muy por encima de la fase de oscuridad está desactivado por defecto: una dilatación sostenida tras una luz (el efecto de un fármaco) es un dato real.',
    "One raw MEYE CSV per recording, from the station's raw/ folder, named {MouseID}[_{treatment}]_photomotor_{light}. Everything between the Mouse ID and 'photomotor' is the treatment, and there may be none; small typos in 'photomotor' and in the light are corrected. The frame rate, the batch and the version (original or CLAHE, chosen by the station) come from videos_manifest.csv: VisoPupil never assumes a frame rate.":
        "Un CSV de MEYE por registro, de la carpeta raw/ de la estación, con el nombre {MouseID}[_{treatment}]_photomotor_{light}. Todo lo que hay entre el Mouse ID y 'photomotor' es el tratamiento, y puede no haberlo; se corrigen pequeñas erratas en 'photomotor' y en la luz. La frecuencia de fotogramas, el lote y la versión (original o CLAHE, elegida por la estación) vienen de videos_manifest.csv: VisoPupil nunca supone una frecuencia de fotogramas.",
    "Read from the station's protocol.json: the nominal onset and offset of every light, in seconds of video time. Each light is one trial. Every number that depends on the protocol (trial windows, alignment, figure axes) comes from it. A Station 1.0.0 folder has no protocol.json and is read as the thesis PLR protocol, which the Data step says.":
        'Se lee del protocol.json de la estación: el encendido y el apagado nominales de cada luz, en segundos del vídeo. Cada luz es un ensayo. Todo número que depende del protocolo (ventanas de los ensayos, alineamiento, ejes de las figuras) sale de él. Una carpeta de Station 1.0.0 no tiene protocol.json y se lee como el protocolo PLR de la tesis, cosa que el paso Datos indica.',
    "The folder VisoPupil Station writes on the computer that holds the videos: the chosen MEYE output of every recording, the stimulus times, the protocol and the experimenter's exclusions. Pupil Analysis turns them into per-trial metrics, a per-animal table and group curves; the other two modes compare and plot them.":
        'La carpeta que VisoPupil Station escribe en el ordenador que guarda los vídeos: la salida de MEYE elegida de cada registro, los tiempos de los estímulos, el protocolo y las exclusiones del experimentador. Pupil Analysis la convierte en métricas por ensayo, una tabla por animal y curvas de grupo; los otros dos modos las comparan y las representan.',
    "The station found each light's real onset and offset from the video's brightness: detected edges, paired ones (both edges from the strongest pulse of the light's length when an edge was missed), ones derived from the other edge, and nominal ones where the light was invisible to the camera (uv, mostly). The windows start at the real times and the curves are aligned on them. Untick to use the nominal times only.":
        'La estación encontró el encendido y el apagado reales de cada luz a partir del brillo del vídeo: bordes detectados, emparejados (ambos bordes del pulso más intenso con la duración de la luz cuando se perdió un borde), derivados del otro borde, y nominales donde la luz era invisible para la cámara (sobre todo uv). Las ventanas empiezan en los tiempos reales y las curvas se alinean con ellos. Desmarca la casilla para usar solo los tiempos nominales.',
    "The step warns when an animal misses a condition, and when groups were recorded unevenly across batches. Statistical Analysis's default mixed model keeps animals that miss a condition; a repeated-measures ANOVA drops them.":
        'El paso avisa cuando a un animal le falta una condición, y cuando los grupos se registraron de forma desigual entre lotes. El modelo mixto que Statistical Analysis usa por defecto conserva a los animales a los que les falta una condición; un ANOVA de medidas repetidas los descarta.',
    'Written by the experimenter in the videos folder before any analysis and passed on by the station, each with its reason. An excluded recording is not analysed at all; an excluded trial keeps its row, marked, is masked in the curves and gives no alignment point. An exclusion is never undone because the data look good.':
        'Escritas por el experimentador en la carpeta de los vídeos antes de cualquier análisis y transmitidas por la estación, cada una con su motivo. Un registro excluido no se analiza en absoluto; un ensayo excluido conserva su fila, marcada, se enmascara en las curvas y no aporta punto de alineamiento. Una exclusión nunca se deshace porque los datos parezcan buenos.',
    'A Hampel filter on the major axis and the area removes isolated spikes: values further from the local median than this many robust standard deviations.':
        'Un filtro de Hampel sobre el eje mayor y el área elimina picos aislados: valores más alejados de la mediana local que este número de desviaciones estándar robustas.',
    'Batches are uneven across {col}: {groups} lack a batch the others have. Batch is confounded with recording date and resolution.':
        'Los lotes están desequilibrados entre los grupos de {col}: a {groups} les falta un lote que los demás tienen. El lote va unido a la fecha de registro y a la resolución.',
    'Checks':
        'Comprobaciones',
    'CHECKS':
        'COMPROBACIONES',
    'Data folder holds no VisoPupil Station folder (raw/ and videos_manifest.csv).':
        'La carpeta de datos no contiene ninguna carpeta de VisoPupil Station (raw/ y videos_manifest.csv).',
    "Detection confidence, corrections and the temporal filter are the inference station's own coverage filters, the ones it chose between each video's original and CLAHE versions with. They stay locked so that both apply the same rules.":
        'La confianza de detección, las correcciones y el filtro temporal son los filtros de cobertura de la propia estación de inferencia, con los que eligió entre la versión original y la CLAHE de cada vídeo. Permanecen bloqueados para que ambas apliquen las mismas reglas.',
    'Every check passed.':
        'Todas las comprobaciones se superaron.',
    "Every threshold used to clean the pupil trace and to measure each response. The detection filters are the station's own and stay locked unless you unlock them.":
        'Cada umbral usado para limpiar la traza de la pupila y medir cada respuesta. Los filtros de detección son los de la estación y permanecen bloqueados salvo que los desbloquees.',
    'Exclusions':
        'Exclusiones',
    'EXCLUSIONS':
        'EXCLUSIONES',
    'No VisoPupil Station folder found: Data folder, or one of its subfolders, must hold raw/ and videos_manifest.csv.':
        'No se encontró ninguna carpeta de VisoPupil Station: la carpeta de datos, o una de sus subcarpetas, debe contener raw/ y videos_manifest.csv.',
    'No protocol: check the Data step.':
        'No hay protocolo: revisa el paso Datos.',
    'No recording can be analysed.':
        'No se puede analizar ningún registro.',
    "One raw MEYE CSV per recording, from the station's raw/ folder. The frame rate, batch and version come from its videos_manifest.csv, never from an assumption; coverage is the share of genuinely detected frames; timing says how the light edges were found.":
        'Un CSV de MEYE por registro, de la carpeta raw/ de la estación. La frecuencia de fotogramas, el lote y la versión vienen de su videos_manifest.csv, nunca de una suposición; la cobertura es la proporción de fotogramas realmente detectados; la temporización dice cómo se encontraron los bordes de la luz.',
    'Recorded by the station in protocol.json, and read only: every number that depends on the protocol (trial windows, alignment, figure axes) comes from it.':
        'Registrado por la estación en protocol.json y de solo lectura: todo número que depende del protocolo (ventanas de los ensayos, alineamiento, ejes de las figuras) sale de él.',
    'Station filters':
        'Filtros de la estación',
    'STATION FILTERS':
        'FILTROS DE LA ESTACIÓN',
    "The VisoPupil Station folder(s) in Data folder: every recording with its frame rate, batch and version from the station's manifest, and the checks of what the station wrote. Then the metadata naming each animal's group.":
        'La carpeta o carpetas de VisoPupil Station en la carpeta de datos: cada registro con su frecuencia de fotogramas, lote y versión según el manifiesto de la estación, y las comprobaciones de lo que escribió la estación. Después, los metadatos que nombran el grupo de cada animal.',
    'The folder could not be read: {error}':
        'No se pudo leer la carpeta: {error}',
    "The pre window gives each trial's baseline; the post window its recovery. Coverage is counted over each window's full length, so a window cut short by the end of a recording does not look complete.":
        'La ventana previa da la línea base de cada ensayo; la posterior, su recuperación. La cobertura se cuenta sobre la longitud completa de cada ventana, así que una ventana cortada por el final de un registro no parece completa.',
    'The protocol the station recorded in protocol.json, and the exclusions with their reasons. The trial windows are cut from it.':
        'El protocolo que la estación registró en protocol.json, y las exclusiones con sus motivos. Las ventanas de los ensayos se recortan a partir de él.',
    "The station measured each light's real onset and offset from the video's brightness where it could; the rest are the protocol's nominal times. The real times drift by up to several seconds between recordings.":
        'La estación midió el encendido y el apagado reales de cada luz a partir del brillo del vídeo donde pudo; el resto son los tiempos nominales del protocolo. Los tiempos reales varían varios segundos entre registros.',
    "Trial {k}'s post window ends after the protocol's minimum duration ({end:g} s): its post metrics will be empty in most recordings.":
        'La ventana posterior del ensayo {k} termina después de la duración mínima del protocolo ({end:g} s): sus métricas posteriores quedarán vacías en la mayoría de los registros.',
    "Trial {k}'s post window reaches trial {n}'s onset.":
        'La ventana posterior del ensayo {k} alcanza el encendido del ensayo {n}.',
    'Unlock the station filters':
        'Desbloquear los filtros de la estación',
    "Unlocked: changed values no longer match the filters the station chose each video's version with, and the report says so.":
        'Desbloqueados: los valores cambiados ya no coinciden con los filtros con los que la estación eligió la versión de cada vídeo, y el informe lo indica.',
    "Use the station's measured times (otherwise the nominal times only)":
        'Usar los tiempos medidos por la estación (si no, solo los nominales)',
    "What VisoPupil checked in the station's output. A red line stops the analysis; an amber one names a recording left out or a setting to be aware of.":
        'Lo que VisoPupil comprobó en la salida de la estación. Una línea roja detiene el análisis; una ámbar nombra un registro que se deja fuera o un ajuste a tener en cuenta.',
    'Written by the experimenter before any analysis and passed on by the station. An excluded video is not analysed; an excluded trial keeps its row, marked, and is masked in the curves. An exclusion is never undone because the data look good.':
        'Escritas por el experimentador antes de cualquier análisis y transmitidas por la estación. Un vídeo excluido no se analiza; un ensayo excluido conserva su fila, marcada, y se enmascara en las curvas. Una exclusión nunca se deshace porque los datos parezcan buenos.',
    '{n} animal(s) miss at least one condition ({animals}). The mixed model keeps them; a complete-case test leaves them out.':
        'A {n} animal(es) les falta al menos una condición ({animals}). El modelo mixto los conserva; una prueba de casos completos los deja fuera.',
    '{n} animal(s) have recordings but no row in the metadata ({animals}). They are analysed, but have no group, so every comparison between groups leaves them out.':
        '{n} animal(es) tienen grabaciones pero ninguna fila en el metadata ({animals}). Se analizan, pero sin grupo, así que toda comparación entre grupos los deja fuera.',
    'Treatment varies within each animal, so it is tested across the conditions as repeated measures (Condition comparison below), never as a between-animal factor.':
        'El tratamiento varía dentro de cada animal, así que se analiza entre las condiciones como medidas repetidas (Comparación de condiciones, abajo), nunca como un factor entre animales.',
    'Treatment is tested through Condition comparison: turn it on below, or pick another factor.':
        'El tratamiento se analiza mediante la Comparación de condiciones: actívala abajo o elige otro factor.',
    '{n} excluded by the protocol':
        '{n} excluidos por el protocolo',
    '{n} station folder':
        '{n} carpeta de estación',
    '{n} station folders':
        '{n} carpetas de estación',
    '{n} trial':
        '{n} ensayo',
    '{n} trials':
        '{n} ensayos',
    '{video}, trial {k}':
        '{video}, ensayo {k}',
    '{video}, whole recording':
        '{video}, registro completo',
    '× or ÷ the 11-frame median':
        '× o ÷ la mediana de 11 fotogramas',
    'Coverage':
        'Cobertura',
    'Timing':
        'Temporización',
    'Excluded':
        'Excluido',
    'Light (s)':
        'Luz (s)',
    'Onset (s)':
        'Encendido (s)',
    'Offset (s)':
        'Apagado (s)',
    'Trial':
        'Ensayo',
    'detected':
        'detectado',
    'nominal':
        'nominal',
    'paired':
        'emparejado',
    'derived':
        'derivado',
    'PROTOCOL':
        'PROTOCOLO',
    'RECORDINGS':
        'REGISTROS',
    'WINDOWS':
        'VENTANAS',
    'STIMULUS TIMES':
        'TIEMPOS DEL ESTÍMULO',
    'METADATA':
        'METADATOS',
    'Remove the value':
        'Eliminar el valor',
    'Light mode':
        'Claro',
    'Dark mode':
        'Oscuro',
    'License':
        'Licencia',
    'Free for noncommercial research and teaching (PolyForm Noncommercial 1.0.0). Commercial use requires a separate license.':
        'Uso gratuito en investigación y docencia sin fines comerciales (PolyForm Noncommercial 1.0.0). El uso comercial requiere una licencia aparte.',
    'Show license':
        'Ver la licencia',
    'Match system':
        'Según el sistema',
    'Match system follows the light or dark setting of your computer.':
        'Según el sistema sigue el ajuste claro u oscuro de tu ordenador.',
    'Settings':
        'Ajustes',
    'Language':
        'Idioma',
    'Appearance':
        'Apariencia',
    "No figure was written: none of the checked plot types applies to this table's metrics.":
        'No se escribió ninguna figura: ninguno de los tipos de gráfico marcados se aplica a las métricas de esta tabla.',
    'Preprocessing kept {k} of {n} rows: the Drop rows / Drop row options remove every row with a missing value or an outlier in any measurement. Choose another option on the Preprocessing step.':
        'El preprocesado conservó {k} de {n} filas: las opciones Drop rows / Drop row eliminan toda fila con un valor ausente o un atípico en cualquier medida. Elige otra opción en el paso Preprocesado.',
    '% of baseline':
        '% de la línea base',
    '% of frames detected, per window':
        '% de fotogramas detectados, por ventana',
    "'{column}' does not repeat per animal in this table (each {sample} has exactly one value of it), so it cannot be tested as a Within factor.":
        "'{column}' no se repite por animal en esta tabla (cada {sample} tiene un único valor), así que no puede probarse como factor intrasujeto.",
    "'{column}' is both a factor and the column to split by. Splitting analyses each of its levels separately, so it cannot also be compared as a factor within them.":
        "'{column}' es a la vez factor y columna para separar. Separar analiza cada nivel por su cuenta, así que no puede compararse también como factor dentro de ellos.",
    "'{column}' is picked on both sides. A column either varies between animals or within them, not both.":
        "'{column}' está elegida en los dos lados. Una columna varía entre animales o dentro de ellos, no ambas cosas.",
    '(auto-detect)':
        '(detección automática)',
    '(none)':
        '(ninguno)',
    'A 1 s Savitzky-Golay filter of the ellipse area, the signal every response metric reads. Area rather than diameter: relative changes are about twice as large.':
        'Un filtro Savitzky-Golay de 1 s sobre el área de la elipse, la señal que leen todas las métricas de respuesta. Área en lugar de diámetro: los cambios relativos son aproximadamente el doble.',
    'A cell with fewer valid trials than the minimum stays empty, and that animal is left out of that comparison only. Nothing is imputed: an invented value would shrink the variance and inflate significance.':
        'Una celda con menos ensayos válidos que el mínimo queda vacía, y ese animal se excluye solo de esa comparación. No se imputa nada: un valor inventado reduciría la varianza e inflaría la significación.',
    'A mixed design needs at least one factor on each side: one that varies between animals and one that varies within them.':
        'Un diseño mixto necesita al menos un factor a cada lado: uno que varíe entre animales y otro dentro de ellos.',
    'A nested design needs the column holding the grouping level to model as a random effect, such as litter, cage or cohort.':
        'Un diseño anidado necesita la columna del nivel de agrupación que se modela como efecto aleatorio, como camada, jaula o cohorte.',
    'A trial is analysed only when its pre and stimulus windows each hold at least this share of genuinely detected frames. Below the smallest response there is no constriction to time. The per-animal table needs this many valid trials per animal and condition. The reflex is measured on the pupil area or on its diameter (the major axis); on the diameter the smallest response is converted to its diameter equivalent, so that a 10 % constriction of the area is a 5.1 % constriction of the diameter.':
        'Un ensayo se analiza solo cuando sus ventanas previa y de estímulo tienen cada una al menos esta proporción de fotogramas realmente detectados. Por debajo de la respuesta mínima no hay constricción que cronometrar. La tabla por animal necesita este número de ensayos válidos por animal y condición. El reflejo se mide sobre el área pupilar o sobre su diámetro (el eje mayor); sobre el diámetro, la respuesta mínima se convierte a su equivalente en diámetro, de modo que una constricción del 10 % del área es una constricción del 5,1 % del diámetro.',
    'A trial is analysed when its pre and stimulus windows each hold at least the minimum share of detected frames. A constriction below the smallest response has no timing (t50, t90 and velocity stay empty). A negative constriction, the pupil larger during the light than before it, is kept and listed in the report.':
        'Un ensayo se analiza cuando sus ventanas previa y de estímulo tienen cada una al menos la proporción mínima de fotogramas detectados. Una constricción por debajo de la respuesta mínima no tiene cronometría (t50, t90 y la velocidad quedan vacíos). Una constricción negativa, con la pupila más grande durante la luz que antes, se conserva y se lista en el informe.',
    'A Within factor would need to repeat on the same animal, and no metadata column in the per-animal table does. Use Condition comparison below instead: it tests the treatments and lights each animal was recorded under.':
        'Un factor intrasujeto tendría que repetirse en el mismo animal, y ninguna columna de metadatos de la tabla por animal lo hace. Usa en su lugar la comparación de condiciones de abajo: prueba los tratamientos y las luces bajo los que se registró cada animal.',
    'A {design} design needs a column identifying which animal each row belongs to, and none was found. Check that the per-animal table still carries its Mouse_ID column.':
        'Un diseño {design} necesita una columna que identifique a qué animal pertenece cada fila, y no se encontró ninguna. Comprueba que la tabla por animal conserva su columna Mouse_ID.',
    'Add column':
        'Añadir columna',
    "Adds Trial (the first light, the second, ...) as a further within-animal factor, using each trial's own value instead of the mean of an animal's trials. A response that changes from the first light to the later ones is then tested rather than averaged away. Every animal needs a value in every condition and trial to enter the repeated-measures test.":
        'Añade Trial (la primera luz, la segunda...) como otro factor intrasujeto, con el valor de cada ensayo en lugar de la media de los ensayos del animal. Así, una respuesta que cambia de la primera luz a las siguientes se prueba en lugar de quedar promediada. Para entrar en la ANOVA de medidas repetidas, cada animal necesita un valor en cada condición y ensayo.',
    'Advanced':
        'Avanzado',
    'Against a reference group (Dunnett)':
        'Frente a un grupo de referencia (Dunnett)',
    'All files':
        'Todos los archivos',
    'All pairwise comparisons':
        'Todas las comparaciones por pares',
    'All pairwise comparisons runs Tukey HSD, Games-Howell or Holm-Bonferroni; Against a reference group runs Dunnett, for a single Between factor.':
        'Todas las comparaciones por pares usa Tukey HSD, Games-Howell u Holm-Bonferroni; Frente a un grupo de referencia usa Dunnett, para un único factor entre sujetos.',
    'Already removed, per trial.':
        'Ya eliminados, por ensayo.',
    'always included':
        'siempre incluida',
    'Analysis complete':
        'Análisis completado',
    'Animals share a higher grouping level whose variability is modelled as a random effect. Example: grouped into several litters, cages or cohorts.':
        'Los animales comparten un nivel de agrupación superior cuya variabilidad se modela como efecto aleatorio. Ejemplo: agrupados en varias camadas, jaulas o cohortes.',
    'Apply':
        'Aplicar',
    'Aquamarine':
        'Aguamarina',
    'At most {n} factors can be compared at once; the analysis modules do not go beyond three-way designs.':
        'Se pueden comparar como máximo {n} factores a la vez; los módulos de análisis no van más allá de diseños de tres vías.',
    "Auto (Shapiro / D'Agostino by n)":
        "Automática (Shapiro / D'Agostino según n)",
    "Auto: Shapiro-Wilk for n < 50, D'Agostino K² for n ≥ 50.":
        "Automática: Shapiro-Wilk para n < 50, D'Agostino K² para n ≥ 50.",
    'Back':
        'Atrás',
    'Barplots':
        'Gráficos de barras',
    'Baseline level for the single Between-subjects Compare by factor (Dunnett needs exactly one, with no other factor active): every other level is tested against it. Autodetected by name (Control, WT, Baseline, Vehicle...); override manually if the default is wrong. It also seeds the fold change baseline offered on the Report step, which can be changed there without affecting the statistics.':
        'Nivel de referencia del único factor entre sujetos (Dunnett necesita exactamente uno, sin otros factores activos): cada otro nivel se compara con él. Se detecta por el nombre (Control, WT, Baseline, Vehicle...); cámbialo si no es el correcto. También fija el valor inicial de la referencia del fold change en el paso Informe, que allí se puede cambiar sin afectar a la estadística.',
    'Batch':
        'Lote',
    'Batch and group':
        'Lote y grupo',
    'Between subject factor':
        'Factor entre sujetos',
    'Between subject factor (2nd)':
        'Factor entre sujetos (2.º)',
    'Between subjects':
        'Entre sujetos',
    'Between subjects and Nested work on the metadata columns. Within and Mixed need a column that repeats per animal, which none does in a one-row-per-animal table; use Condition comparison on the next step for the conditions and trials each animal was recorded under.':
        'Entre sujetos y Anidado trabajan sobre las columnas de metadatos. Intrasujeto y Mixto necesitan una columna que se repita por animal, y ninguna lo hace en una tabla de una fila por animal; usa la comparación de condiciones del paso siguiente para las condiciones y ensayos bajo los que se registró cada animal.',
    'Blue':
        'Azul',
    'Blue-violet':
        'Azul violeta',
    'Bluish green':
        'Verde azulado',
    'Box-Cox':
        'Box-Cox',
    'Browse…':
        'Examinar…',
    'Cadet blue':
        'Azul cadete',
    'Cancel':
        'Cancelar',
    'Cancelled.':
        'Cancelado.',
    'Cancelling…':
        'Cancelando…',
    'Check at least one plot type.':
        'Marca al menos un tipo de gráfico.',
    'Chocolate':
        'Chocolate',
    'Choose a folder':
        'Elige una carpeta',
    'Choose at least one Compare by column.':
        'Elige al menos una columna en Comparar por.',
    'Choose at least one factor to compare, or enable Condition comparison below.':
        'Elige al menos un factor que comparar, o activa la comparación de condiciones de abajo.',
    'Choose the metadata file':
        'Elige el archivo de metadatos',
    'Choose which sections to include and the reference group for fold change. Nothing here changes the statistics.':
        'Elige qué secciones incluir y el grupo de referencia para el fold change. Nada de aquí cambia la estadística.',
    'Citation and documentation':
        'Cita y documentación',
    'Clean MEYE pupil traces and measure every light response, per trial and per animal, with the group curves.':
        'Limpia las trazas de pupila de MEYE y mide cada respuesta a la luz, por ensayo y por animal, con las curvas de grupo.',
    'Cleaning':
        'Limpieza',
    'Cleans every recording, measures every trial, removes outliers, writes per_trial.csv and pupil_metrics_report.csv, builds the group curves and their figures, and opens the Pupil analysis report.':
        'Limpia cada grabación, mide cada ensayo, elimina valores atípicos, escribe per_trial.csv y pupil_metrics_report.csv, construye las curvas de grupo y sus figuras, y abre el informe del análisis de pupila.',
    'Close':
        'Cerrar',
    'Colour':
        'Color',
    'Colour for {group}':
        'Color de {group}',
    'Combines both. One factor varies between animals, another within. Example: WT vs KO (between) × baseline vs post-treatment (within).':
        'Combina ambos. Un factor varía entre animales y otro dentro de cada animal. Ejemplo: WT frente a KO (entre) × basal frente a postratamiento (intra).',
    'Compare':
        'Comparar',
    'Compare by':
        'Comparar por',
    'Compare by (2nd)':
        'Comparar por (2.º)',
    'Compare by (3rd)':
        'Comparar por (3.º)',
    'Compare by columns define the fixed effects (up to three). The Random effect column (e.g. Litter, Cage, Cohort), picked on the Design step, is modelled as a random intercept.':
        'Las columnas de Comparar por definen los efectos fijos (hasta tres). La columna de efecto aleatorio (p. ej. camada, jaula, cohorte), elegida en el paso Diseño, se modela como intercepto aleatorio.',
    "Compare conditions, trials and groups with the suite's designs, and report every decision.":
        'Compara condiciones, ensayos y grupos con los diseños de la suite, e informa de cada decisión.',
    'Compare the trials too':
        'Comparar también los ensayos',
    'Compare the trials too (Trial as a within-animal factor)':
        'Comparar también los ensayos (Trial como factor intrasujeto)',
    'Comparisons':
        'Comparaciones',
    'Condition comparison':
        'Comparación de condiciones',
    'Condition comparison across {conds}':
        'Comparación de condiciones entre {conds}',
    'Condition comparisons, heatmaps and group curves, as publication-ready figures.':
        'Comparaciones de condiciones, mapas de calor y curvas de grupo, como figuras listas para publicar.',
    'Configuration':
        'Configuración',
    'constriction ratio':
        'cociente de constricción',
    'Coral':
        'Coral',
    'Cornflower blue':
        'Azul aciano',
    'Correcting across measurements…':
        'Corrigiendo entre medidas…',
    'Corrections':
        'Correcciones',
    'Could not open the analysis:':
        'No se pudo abrir el análisis:',
    'Could not prepare the example:':
        'No se pudo preparar el ejemplo:',
    'Could not save the analysis:':
        'No se pudo guardar el análisis:',
    'Crimson':
        'Carmesí',
    'Custom hex':
        'Hex personalizado',
    'Dark':
        'Oscuridad',
    'Dark cyan':
        'Cian oscuro',
    'Dark green':
        'Verde oscuro',
    'Dark olive green':
        'Verde oliva oscuro',
    'Dark orange':
        'Naranja oscuro',
    'Dark orchid':
        'Orquídea oscuro',
    'Dark red':
        'Rojo oscuro',
    'Data':
        'Datos',
    'Data design':
        'Diseño de los datos',
    'Data folder':
        'Carpeta de datos',
    'Decides between the parametric test and its rank-based alternative for each measurement.':
        'Decide entre la prueba paramétrica y su alternativa basada en rangos para cada medida.',
    'Declare the experimental design first. The factor pickers on the next step adapt to it.':
        'Declara primero el diseño experimental. Los selectores de factores del paso siguiente se adaptan a él.',
    'Declare the experimental design. Everything downstream follows from what is chosen here.':
        'Declara el diseño experimental. Todo lo que sigue depende de lo que se elija aquí.',
    'Deep pink':
        'Rosa profundo',
    'Deep sky blue':
        'Azul cielo intenso',
    'Design':
        'Diseño',
    'Detection':
        'Detección',
    'Detection confidence':
        'Confianza de la detección',
    "Detections that cannot be a pupil are removed as well: too small against this recording's own baseline, a sudden jump in size against the neighbouring frames, or a sudden jump of the centre.":
        'También se eliminan las detecciones que no pueden ser una pupila: demasiado pequeñas frente a la línea base de la propia grabación, un salto brusco de tamaño frente a los fotogramas vecinos o un salto brusco del centro.',
    'Distribution checks':
        'Comprobación de distribuciones',
    'Dodger blue':
        'Azul brillante',
    'Done.':
        'Hecho.',
    'Draw the figures separately for each value of this column, one subfolder per level.':
        'Dibuja las figuras por separado para cada valor de esta columna, una subcarpeta por nivel.',
    'Drop row':
        'Eliminar fila',
    'Drop rows':
        'Eliminar filas',
    'Dunnett needs exactly one Between-subjects factor with no other factors active. This design will run its own all-pairs post-hoc instead. Pick "All pairwise comparisons" on the Design step to match what will actually run, or reduce to a single Between factor to use Dunnett.':
        'Dunnett necesita exactamente un factor entre sujetos y ningún otro factor activo. Este diseño hará en su lugar todas las comparaciones por pares. Elige "Todas las comparaciones por pares" en el paso Diseño para que coincida con lo que se ejecutará, o deja un único factor entre sujetos para usar Dunnett.',
    'Each animal belongs to one group only. Example: comparing WT against KO.':
        'Cada animal pertenece a un solo grupo. Ejemplo: comparar WT con KO.',
    'Each Compare by column is a between-subject grouping (e.g. Genotype, Group). Add up to two more for an N-way ANOVA with interactions.':
        'Cada columna de Comparar por es una agrupación entre sujetos (p. ej. genotipo, grupo). Añade hasta dos más para un ANOVA de N vías con interacciones.',
    'Each light of a recording becomes a level of Trial, so a response that changes from the first light to the later ones is tested instead of averaged. Every animal then needs a value in every condition and trial.':
        'Cada luz de una grabación pasa a ser un nivel de Trial, así una respuesta que cambia de la primera luz a las siguientes se prueba en lugar de promediarse. Cada animal necesita entonces un valor en cada condición y ensayo.',
    "Each variable's effect against the n behind it. Catches the large-effect / low-n findings that are least likely to replicate.":
        'El efecto de cada variable frente a su n. Señala los hallazgos de efecto grande y n pequeño, los que menos probablemente se replican.',
    'Effect distribution':
        'Distribución de efectos',
    'Effect matrix':
        'Matriz de efectos',
    'Effect vs sample size':
        'Efecto frente a tamaño muestral',
    'Every pupil metric per condition, listed read-only. The per-condition trial counts are quality information and are never tested.':
        'Cada métrica de pupila por condición, en solo lectura. Los recuentos de ensayos por condición son información de calidad y nunca se prueban.',
    'Every setting that shaped the numbers, so the analysis can be repeated exactly, collapsed by default.':
        'Todos los ajustes que determinaron los resultados, para poder repetir el análisis exactamente; plegado por defecto.',
    'Experimental design':
        'Diseño experimental',
    'Factors':
        'Factores',
    'Figures ready':
        'Figuras listas',
    'Fill in the fields above to enable.':
        'Completa los campos de arriba para activarlo.',
    'Firebrick':
        'Ladrillo',
    'Fold change':
        'Fold change',
    'Forest green':
        'Verde bosque',
    'fps':
        'fps',
    'Frames':
        'Fotogramas',
    'frames':
        'fotogramas',
    'Frames MEYE is not confident about are not detections: the eye score says whether an eye is in view, the pupil score whether the pupil was found, the blink score whether the eye was closing.':
        'Los fotogramas en los que MEYE no tiene confianza no son detecciones: la puntuación del ojo indica si hay un ojo a la vista, la de la pupila si se encontró la pupila y la de parpadeo si el ojo se estaba cerrando.',
    'Gaps and signal':
        'Huecos y señal',
    'Generate plots':
        'Generar gráficos',
    'Generating figures…':
        'Generando figuras…',
    'Generating the figures':
        'Generando las figuras',
    'Get started':
        'Empezar',
    'Getting started':
        'Primeros pasos',
    'Gold':
        'Oro',
    'Goldenrod':
        'Vara de oro',
    'Group colours':
        'Colores de los grupos',
    'Group curves':
        'Curvas de grupo',
    'Group median / mode':
        'Mediana / moda del grupo',
    'Grouping':
        'Agrupación',
    'Grouping columns':
        'Columnas de agrupación',
    'Groups to plot':
        'Grupos a representar',
    'Heatmaps':
        'Mapas de calor',
    'Help':
        'Ayuda',
    'Home':
        'Inicio',
    'Homoscedasticity test':
        'Prueba de homocedasticidad',
    'Hot pink':
        'Rosa intenso',
    'How the pairwise comparisons are resolved once the omnibus test has run. Independent groups only: a Within design always compares all pairs.':
        'Cómo se resuelven las comparaciones por pares tras la prueba ómnibus. Solo grupos independientes: un diseño intrasujeto compara siempre todos los pares.',
    'How the per-animal values are checked before the tests.':
        'Cómo se comprueban los valores por animal antes de las pruebas.',
    'Indian red':
        'Rojo indio',
    'Indigo':
        'Índigo',
    'Interpolate':
        'Interpolar',
    'IQR × 1.5':
        'IQR × 1,5',
    'IQR × 3.0':
        'IQR × 3,0',
    "It does not segment the pupil. MEYE does that, upstream, and VisoPupil starts from its output, the way VisoTrack starts from SLEAP's. Please cite MEYE (Mazziotti et al., 2021, eNeuro) along with VisoPupil.":
        'No segmenta la pupila. Eso lo hace MEYE, antes, y VisoPupil parte de su salida, igual que VisoTrack parte de la de SLEAP. Cita MEYE (Mazziotti et al., 2021, eNeuro) junto con VisoPupil.',
    'Keep and flag':
        'Mantener y marcar',
    'Khaki':
        'Caqui',
    'Kind':
        'Tipo',
    'Kinetic filter window':
        'Ventana del filtro cinético',
    'Kinetic signal':
        'Señal cinética',
    'Largest centre jump':
        'Mayor salto del centro',
    'Largest plausible area':
        'Mayor área plausible',
    'Largest size jump':
        'Mayor salto de tamaño',
    'Lavender-blush':
        'Lavanda',
    'Left missing.':
        'Se dejan vacíos.',
    'Levene (median)':
        'Levene (mediana)',
    'Levene centred on the median.':
        'Levene centrada en la mediana.',
    'Light':
        'Luz',
    'Light coral':
        'Coral claro',
    'Light green':
        'Verde claro',
    'Light salmon':
        'Salmón claro',
    'Light sea green':
        'Verde mar claro',
    'Light sky blue':
        'Azul cielo claro',
    'Lime green':
        'Verde lima',
    'Lineplots':
        'Gráficos de líneas',
    'Lineplots: mean ± SD of a metric across its conditions. Barplots: one file per condition, for a metric recorded in one condition only. Heatmaps: groups as rows and conditions as columns. Group curves: the animal-adjusted mean ± SD time courses (pupil area, pupil diameter, velocity, hippus, detection score), drawn with these groups and colours, and heatmaps of the area, diameter, velocity and hippus (white for no change, black for constriction, red for dilation). Metrics that can be negative get an axis that shows it.':
        'Gráficos de líneas: media ± DE de una métrica a lo largo de sus condiciones. Gráficos de barras: un archivo por condición, para una métrica registrada en una sola condición. Mapas de calor: grupos en filas y condiciones en columnas. Curvas de grupo: los cursos temporales de la media ± DE ajustada por animal (área pupilar, diámetro pupilar, velocidad, hippus, puntuación de detección), dibujados con estos grupos y colores, y mapas de calor del área, el diámetro, la velocidad y el hippus (blanco sin cambio, negro para la constricción, rojo para la dilatación). Las métricas que pueden ser negativas tienen un eje que lo muestra.',
    'Load a project with metadata to assign group colours.':
        'Carga un proyecto con metadatos para asignar colores a los grupos.',
    'log(x + 1)':
        'log(x + 1)',
    'Magenta':
        'Magenta',
    'Maximum blink score':
        'Puntuación máxima de parpadeo',
    'Mean':
        'Media',
    'Measurement columns':
        'Columnas de medidas',
    'Medium purple':
        'Púrpura medio',
    'Medium sea green':
        'Verde mar medio',
    'Medium turquoise':
        'Turquesa medio',
    'Metadata':
        'Metadatos',
    'Method':
        'Método',
    'Midnight blue':
        'Azul medianoche',
    'min':
        'min',
    'Min-max normalize':
        'Normalizar (mín-máx)',
    'Minimum coverage':
        'Cobertura mínima',
    'Minimum eye score':
        'Puntuación mínima del ojo',
    'Minimum pupil score':
        'Puntuación mínima de la pupila',
    'Minimum valid trials':
        'Ensayos válidos mínimos',
    'Minutes':
        'Minutos',
    'Missing values':
        'Valores faltantes',
    'Mixed':
        'Mixto',
    'Mixed model (the default): a random intercept per animal, the factors picked and the conditions with every interaction, fitted on whatever each animal has, so incomplete animals stay in. Each factor and interaction gets one F test (with no value missing, the repeated-measures ANOVA\'s own), then pairwise comparisons of the estimated means, overall and within each level of every other factor, Holm-corrected. Repeated-measures ANOVA: the classical test, on complete animals only.':
        'Modelo mixto (por defecto): un intercepto aleatorio por animal, los factores elegidos y las condiciones con todas sus interacciones, ajustado con lo que tenga cada animal, de modo que los animales incompletos se mantienen. Cada factor e interacción recibe una prueba F (sin valores ausentes, la misma de la ANOVA de medidas repetidas) y después comparaciones por pares de las medias estimadas, en conjunto y dentro de cada nivel de los demás factores, con corrección de Holm. ANOVA de medidas repetidas: la prueba clásica, solo con animales completos.',
    'Mixed model, random intercept per animal (recommended)':
        'Modelo mixto, intercepto aleatorio por animal (recomendado)',
    'Model for the conditions':
        'Modelo para las condiciones',
    'Modified Z':
        'Z modificada',
    'Modified Z-score > 3.5':
        'Puntuación Z modificada > 3.5',
    'Mouse ID':
        'Mouse ID',
    'Navy':
        'Azul marino',
    'Nested (random effect)':
        'Anidado (efecto aleatorio)',
    'Nested design only: the higher grouping unit (litter, cage, cohort) modelled as a random intercept.':
        'Solo diseño anidado: la unidad de agrupación superior (camada, jaula, cohorte) modelada como intercepto aleatorio.',
    'Next':
        'Siguiente',
    'No data at hand? Load an example project':
        '¿Sin datos a mano? Carga un proyecto de ejemplo',
    'No group values found.':
        'No se encontraron valores de grupo.',
    'No grouping column has two or more levels, and every animal was recorded under one condition only, so there is nothing to compare. Go back to Metadata and check your grouping columns.':
        'Ninguna columna de agrupación tiene dos o más niveles, y cada animal se registró bajo una sola condición, así que no hay nada que comparar. Vuelve a Metadatos y revisa tus columnas de agrupación.',
    'No grouping column has two or more levels, so there is nothing to plot by. Go back to Data and check your grouping columns.':
        'Ninguna columna de agrupación tiene dos o más niveles, así que no hay nada por lo que agrupar. Vuelve a Datos y revisa tus columnas de agrupación.',
    'No grouping column varies in this project, so there is nothing to pick as a factor here. Condition comparison below is still available.':
        'Ninguna columna de agrupación varía en este proyecto, así que aquí no hay nada que elegir como factor. La comparación de condiciones de abajo sigue disponible.',
    "No grouping columns were found in this project's metrics report.":
        'No se encontraron columnas de agrupación en el informe de métricas de este proyecto.',
    'No per-animal table was found for this project. Run Pupil analysis first.':
        'No se encontró la tabla por animal de este proyecto. Ejecuta primero el análisis de pupila.',
    'No project yet':
        'Sin proyecto',
    'None':
        'Ninguna',
    'None.':
        'Ninguna.',
    'Normality test':
        'Prueba de normalidad',
    'Not built yet':
        'Aún no disponible',
    'not built yet':
        'aún no construido',
    'Not documented yet':
        'Aún sin documentar',
    'Not found. Run Pupil analysis first to produce the per-animal table.':
        'No encontrado. Ejecuta primero el análisis de pupila para generar la tabla por animal.',
    'Nothing is imputed or replaced':
        'No se imputa ni se reemplaza nada',
    'Olive drab':
        'Oliva apagado',
    "One cell per variable × term, shaded by |effect size|. The bird's-eye view of the whole study, showing where the signal is concentrated, and the one place interactions stay visible in a per-factor report.":
        'Una celda por variable × término, sombreada por |tamaño del efecto|. Vista de conjunto de todo el estudio: muestra dónde se concentra la señal y es donde las interacciones siguen visibles.',
    'One colour per group. Click a swatch to open the colour picker.':
        'Un color por grupo. Haz clic en una muestra para abrir el selector de color.',
    'One swatch per group value found in the Compare-by column. Click a swatch to open the colour picker.':
        'Una muestra por cada valor de grupo de la columna de Comparar por. Haz clic en una muestra para abrir el selector de color.',
    'One swatch per group value. Click a swatch to open the colour picker.':
        'Una muestra por cada valor de grupo. Haz clic en una muestra para abrir el selector de color.',
    'Open':
        'Abrir',
    'Open analysis':
        'Abrir análisis',
    'Open analysis…':
        'Abrir análisis…',
    'Open folder':
        'Abrir carpeta',
    'Open report':
        'Abrir informe',
    'Orange':
        'Naranja',
    'Orchid':
        'Orquídea',
    'Outliers':
        'Valores atípicos',
    'Outliers, missing values and transformations are not offered here: Pupil Analysis already removed outliers per trial, and nothing is imputed or transformed.':
        'Aquí no se ofrecen valores atípicos, valores ausentes ni transformaciones: el análisis de pupila ya eliminó los atípicos por ensayo, y no se imputa ni se transforma nada.',
    'Output folder':
        'Carpeta de resultados',
    'Overview':
        'Resumen',
    'P-curve plus the cumulative discovery curve. Whether the significant results look like genuine effects or like what noise alone would produce.':
        'Curva P y curva acumulada de descubrimientos. Indica si los resultados significativos parecen efectos reales o lo que produciría el ruido por sí solo.',
    'Pale turquoise':
        'Turquesa pálido',
    'per animal and condition':
        'por animal y condición',
    'Peru':
        'Perú',
    'Pick a Compare by column present in the metadata.':
        'Elige en Comparar por una columna presente en los metadatos.',
    'Pick at least one Compare by column above.':
        'Elige al menos una columna en Comparar por arriba.',
    'Pick the columns that colour and group your figures, optionally split them by another column, then assign a colour to each group and run.':
        'Elige las columnas que colorean y agrupan tus figuras, sepáralas si quieres por otra columna, asigna un color a cada grupo y ejecuta.',
    "Pick the metadata column used to colour and group animals in the curves and the report, choose each group's colour, then run.":
        'Elige la columna de metadatos que colorea y agrupa a los animales en las curvas y en el informe, elige el color de cada grupo y ejecuta.',
    'Pick what defines the groups being compared, optionally split the analysis by another column, and set the baseline level.':
        'Elige lo que define los grupos que se comparan, separa opcionalmente el análisis por otra columna y fija el nivel de referencia.',
    'Please cite: [Authors: to be defined]. Journal (year). v1.0. Full documentation: github.com/michaeldespitiaarias/VisoPupil.':
        'Cita: [Autores: por definir]. Revista (año). v1.0. Documentación completa: github.com/michaeldespitiaarias/VisoPupil.',
    'Plot types':
        'Tipos de gráfico',
    'Plots':
        'Gráficos',
    'Plum':
        'Ciruela',
    'plus Condition comparison':
        'más la comparación de condiciones',
    'Point VisoPupil at a metadata file above.':
        'Indica a VisoPupil un archivo de metadatos arriba.',
    'Post hoc':
        'Post hoc',
    'Post-hoc comparisons':
        'Comparaciones post hoc',
    'Post-stimulus window':
        'Ventana posterior al estímulo',
    'Powder blue':
        'Azul polvo',
    'Pre-stimulus window':
        'Ventana previa al estímulo',
    'Preparing the table…':
        'Preparando la tabla…',
    'Preprocessing':
        'Preprocesado',
    'Press Get started, then set the data folder, the output folder and a project name. Pupil Analysis opens once those are filled in; Statistical Analysis and Plots open once Pupil Analysis has written its per-animal table for this project.':
        'Pulsa Empezar y fija la carpeta de datos, la carpeta de salida y un nombre de proyecto. El análisis de pupila se abre cuando estén rellenos; el análisis estadístico y los gráficos se abren cuando el análisis de pupila haya escrito la tabla por animal de este proyecto.',
    'Project':
        'Proyecto',
    'Project name':
        'Nombre del proyecto',
    'Protocol':
        'Protocolo',
    'Pupil analysis':
        'Análisis de pupila',
    'Pupil Analysis cleans the traces and measures the responses. Statistical Analysis compares conditions, trials and groups. Plots draws the metrics and the group curves.':
        'El análisis de pupila limpia las trazas y mide las respuestas. El análisis estadístico compara condiciones, ensayos y grupos. Los gráficos dibujan las métricas y las curvas de grupo.',
    'Pupil analysis complete':
        'Análisis de pupila completado',
    "Pupil Analysis removed outlying values within each condition × trial cell (Tukey's fences), leaving them empty rather than replacing them. Nothing is screened again here.":
        'El análisis de pupila eliminó los valores atípicos dentro de cada celda condición × ensayo (vallas de Tukey), dejándolos vacíos en lugar de reemplazarlos. Aquí no se vuelve a filtrar nada.',
    'Pupillary light reflex  ·  Reproducible reporting':
        'Reflejo pupilar a la luz  ·  Informes reproducibles',
    'Purple':
        'Púrpura',
    'Random effect column':
        'Columna de efecto aleatorio',
    'RECENT ANALYSES':
        'ANÁLISIS RECIENTES',
    'Recent analyses':
        'Análisis recientes',
    'Recommended defaults':
        'Valores recomendados',
    'Recording':
        'Grabación',
    'Recordings':
        'Grabaciones',
    'Recordings per batch and group, to spot a group recorded mostly in one batch before running.':
        'Grabaciones por lote y grupo, para detectar antes de ejecutar un grupo registrado sobre todo en un lote.',
    'Recordings per batch and group. Batch is confounded with recording date and resolution, so a group recorded mostly in one batch cannot be told apart from that batch.':
        'Grabaciones por lote y grupo. El lote está confundido con la fecha y la resolución de grabación, así que un grupo registrado sobre todo en un lote no se puede distinguir de ese lote.',
    'Red':
        'Rojo',
    'Reddish purple':
        'Púrpura rojizo',
    'Reference group':
        'Grupo de referencia',
    'Remove':
        'Quitar',
    'Remove areas far above the dark phase':
        'Eliminar áreas muy por encima de la fase oscura',
    'Remove last':
        'Quitar la última',
    "Removed frames are interpolated linearly, short gaps first. Optionally, areas far above anything seen in the dark can be removed as well; this is off by default, because a sustained dilation after a light (a drug's effect) is real data. The kinetic filter smooths the area just enough for the response metrics, which all read it.":
        'Los fotogramas eliminados se interpolan linealmente, primero los huecos cortos. Opcionalmente, también pueden eliminarse áreas muy por encima de cualquier valor visto en la oscuridad; está desactivado por defecto, porque una dilatación sostenida tras una luz (el efecto de un fármaco) es un dato real. El filtro cinético suaviza el área lo justo para las métricas de respuesta, que la leen todas.',
    'Repeated-measures ANOVA, complete animals only':
        'ANOVA de medidas repetidas, solo animales completos',
    'Replace with group median':
        'Sustituir por la mediana del grupo',
    'Report':
        'Informe',
    'Restore defaults':
        'Restaurar valores por defecto',
    'Results visualization':
        'Visualización de resultados',
    'Review and edit the columns available to group and colour your figures by. Add a new one, rename an existing one, or fix a typo.':
        'Revisa y edita las columnas disponibles para agrupar y colorear tus figuras. Añade una, renombra una existente o corrige un error.',
    'Review and edit the columns that define your groups. Add a new one, rename an existing one, or fix a typo. Measurement columns are not shown here and cannot be edited.':
        'Revisa y edita las columnas que definen tus grupos. Añade una, renombra una existente o corrige un error. Las columnas de medidas no aparecen aquí y no se pueden editar.',
    'Robustness of the significant hits':
        'Solidez de los resultados significativos',
    'Royal blue':
        'Azul real',
    'Rule':
        'Regla',
    'Run analysis':
        'Ejecutar análisis',
    'Run Pupil analysis first to produce data for this mode.':
        'Ejecuta primero el análisis de pupila para generar datos para este modo.',
    'Run Pupil analysis first.':
        'Ejecuta primero el análisis de pupila.',
    'Run the comparison separately for each value of this column.':
        'Ejecuta la comparación por separado para cada valor de esta columna.',
    'Running the analysis':
        'Ejecutando el análisis',
    'Running the analysis…':
        'Ejecutando el análisis…',
    'Running the pupil analysis':
        'Ejecutando el análisis de pupila',
    'Runs the figures separately for each level of this column, one subfolder per level.':
        'Genera las figuras por separado para cada nivel de esta columna, una subcarpeta por nivel.',
    'Saddle brown':
        'Marrón cuero',
    'Sample sizes, how many measurements were tested and how many moved, before and after correction.':
        'Tamaños muestrales, cuántas medidas se probaron y cuántas cambiaron, antes y después de la corrección.',
    'Sandy brown':
        'Marrón arena',
    'Save analysis':
        'Guardar análisis',
    'Save analysis…':
        'Guardar análisis…',
    'Sea green':
        'Verde mar',
    'seconds':
        'segundos',
    'Sections':
        'Secciones',
    'Set Data folder on the Home page first.':
        'Fija primero la carpeta de datos en la página de inicio.',
    'Set Data folder, Output folder and Project name on the Home page first.':
        'Fija primero la carpeta de datos, la de resultados y el nombre del proyecto en la página de inicio.',
    'Short gap':
        'Hueco corto',
    'Sienna':
        'Siena',
    'Significance landscape':
        'Panorama de significación',
    'Significance threshold α':
        'Umbral de significación α',
    'Sky blue':
        'Azul cielo',
    'Slate blue':
        'Azul pizarra',
    'Smallest plausible area':
        'Menor área plausible',
    'Smallest response':
        'Respuesta mínima',
    'Source':
        'Origen',
    'Split by':
        'Separar por',
    'Split by (optional)':
        'Separar por (opcional)',
    'split by {column}':
        'separado por {column}',
    'Splitting runs the whole analysis separately for each level of that column, producing one report per level, instead of including it as a factor.':
        'Separar ejecuta todo el análisis por separado para cada nivel de esa columna y genera un informe por nivel, en lugar de incluirla como factor.',
    'Spring green':
        'Verde primavera',
    'Square-root':
        'Raíz cuadrada',
    'Starting…':
        'Iniciando…',
    'Statistical analysis':
        'Análisis estadístico',
    'Steel blue':
        'Azul acero',
    'Stimulus times':
        'Tiempos de estímulo',
    'Tables (CSV / Excel / TSV)':
        'Tablas (CSV / Excel / TSV)',
    'Teal':
        'Verde azulado oscuro',
    'Temporal filter':
        'Filtro temporal',
    'Temporal filter threshold':
        'Umbral del filtro temporal',
    'Temporal filter window':
        'Ventana del filtro temporal',
    'Test each measurement across the conditions as well':
        'Probar también cada medida entre las condiciones',
    'Testing across conditions…':
        'Probando entre condiciones…',
    'Tests each metric across the treatments and lights each animal was recorded under, as repeated measures, alone or with the factors above. The step says how many animals miss a condition and would drop out.':
        'Prueba cada métrica entre los tratamientos y las luces bajo los que se registró cada animal, como medidas repetidas, sola o con los factores de arriba. El paso indica cuántos animales no tienen alguna condición y quedarían fuera.',
    'The analysis stopped':
        'El análisis se detuvo',
    'the analysis stopped':
        'el análisis se detuvo',
    'The analysis was opened, but these files were not found:':
        'El análisis se abrió, pero no se encontraron estos archivos:',
    "The baseline the report's log₂ fold change is measured against, for the first Compare by factor. Changing it only changes the report.":
        'La referencia frente a la que se mide el log₂ fold change del informe, para el primer factor de Comparar por. Cambiarla solo cambia el informe.',
    "The classical test (repeated-measures ANOVA). An animal without a value in every condition is left out of that metric's test.":
        'La prueba clásica (ANOVA de medidas repetidas). Un animal sin valor en todas las condiciones queda fuera de la prueba de esa métrica.',
    'The columns identifying or grouping animals, as an editable grid. Mouse_ID stays first and keeps its name.':
        'Las columnas que identifican o agrupan a los animales, como una tabla editable. Mouse_ID sigue en primer lugar y conserva su nombre.',
    'The columns that define the groups, up to three, combined into one grouping shared by every figure.':
        'Las columnas que definen los grupos, hasta tres, combinadas en una agrupación común a todas las figuras.',
    'The columns that define the groups, up to three.':
        'Las columnas que definen los grupos, hasta tres.',
    'The higher grouping unit (Litter, Cage, Cohort...) modelled as a random intercept, so its variability does not inflate the fixed-effect tests.':
        'La unidad de agrupación superior (camada, jaula, cohorte...) se modela como intercepto aleatorio, para que su variabilidad no infle las pruebas de efectos fijos.',
    'The metadata column that groups animals in the group curves and the report. Every metadata column is carried into the per-animal table, for Statistical Analysis and Plots to use later.':
        'La columna de metadatos que agrupa a los animales en las curvas de grupo y en el informe. Todas las columnas de metadatos pasan a la tabla por animal, para que el análisis estadístico y los gráficos las usen después.',
    'The metadata column used to colour and group animals in the group curves and the report. Every metadata column is carried into the per-animal table as it is, for Statistical Analysis and Plots to compare or split by later.':
        'La columna de metadatos que colorea y agrupa a los animales en las curvas de grupo y en el informe. Todas las columnas de metadatos pasan tal cual a la tabla por animal, para que el análisis estadístico y los gráficos comparen o separen por ellas después.',
    'The metrics arrive already cleaned: outliers were removed per trial in Pupil Analysis, and nothing is imputed, screened again or transformed here. Filling a missing cell with a group median would shrink the variance and inflate significance.':
        'Las métricas llegan ya limpias: los atípicos se eliminaron por ensayo en el análisis de pupila, y aquí no se imputa, no se vuelve a filtrar ni se transforma nada. Rellenar una celda vacía con la mediana del grupo reduciría la varianza e inflaría la significación.',
    'The metrics keep their own units (% of baseline, seconds, ratio), which is what makes them readable.':
        'Las métricas conservan sus propias unidades (% de la línea base, segundos, cociente), que es lo que las hace legibles.',
    "The most reliable equal-variance check on skewed data; unequal variances route to Welch's tests.":
        'La comprobación de igualdad de varianzas más fiable con datos asimétricos; las varianzas desiguales llevan a las pruebas de Welch.',
    'The normality and equal-variance checks decide between the parametric test and its rank-based or Welch alternative, for each measurement.':
        'Las comprobaciones de normalidad y de igualdad de varianzas deciden entre la prueba paramétrica y su alternativa por rangos o de Welch, para cada medida.',
    'The per-animal table holds no pupil metric.':
        'La tabla por animal no contiene ninguna métrica de pupila.',
    'The per-animal values arrive already cleaned by Pupil Analysis, so they are only checked before the tests. Switch to Advanced to change the checks.':
        'Los valores por animal llegan ya limpios del análisis de pupila, así que solo se comprueban antes de las pruebas. Cambia a Avanzado para modificar las comprobaciones.',
    'The pre window ({pre:g} s) is longer than the dark period before the first light ({dark:g} s).':
        'La ventana previa ({pre:g} s) es más larga que el periodo de oscuridad antes de la primera luz ({dark:g} s).',
    'The pupillary light reflex stage of VisoSuite, as its own application. It reads MEYE pupil segmentations of infrared videos (one CSV per recording), cleans each trace, measures every light response, summarises them per animal and per group, and compares conditions and groups with the same care for provenance as the rest of the suite.':
        'La etapa de reflejo pupilar a la luz de VisoSuite, como aplicación propia. Lee segmentaciones de pupila de MEYE de vídeos infrarrojos (un CSV por grabación), limpia cada traza, mide cada respuesta a la luz, las resume por animal y por grupo, y compara condiciones y grupos con el mismo cuidado por la trazabilidad que el resto de la suite.',
    'The same animal is measured across the compared conditions. Example: comparing a baseline session against a post-treatment session.':
        'El mismo animal se mide en las condiciones comparadas. Ejemplo: comparar una sesión basal con una sesión postratamiento.',
    "The same per-animal table and grouping grid as Statistical Analysis's Metadata step; edits carry over.":
        'La misma tabla por animal y la misma tabla de agrupación que el paso Metadatos del análisis estadístico; los cambios se conservan.',
    'The significance threshold has to be between 0 and 1.':
        'El umbral de significación tiene que estar entre 0 y 1.',
    "The significance threshold must be a number, not '{value}'.":
        "El umbral de significación debe ser un número, no '{value}'.",
    "The subfolder created inside the output folder for the results of "
    "this project. It is proposed from the name of the data folder and "
    "is not overwritten once edited.":
        "La subcarpeta creada dentro de la carpeta de salida para los "
        "resultados de este proyecto. Se propone a partir del nombre de "
        "la carpeta de datos y no se sobrescribe una vez editado.",
    "The suite's statistical report, with a reference group for fold change and optional sections. Nothing here changes the statistics.":
        'El informe estadístico de la suite, con un grupo de referencia para el fold change y secciones opcionales. Nada de aquí cambia la estadística.',
    "The table naming each animal's group (Genotype, Gender, Group...), with a Mouse ID column matching the recording names. Shown as an editable grid: add a column, rename one, or fix a typo. The Mouse ID column stays first and keeps its name.":
        'La tabla con el grupo de cada animal (Genotype, Gender, Group...), con una columna Mouse ID que coincida con los nombres de las grabaciones. Se muestra como tabla editable: añade una columna, renombra una o corrige una errata. La columna Mouse ID sigue en primer lugar y conserva su nombre.',
    "The table naming each animal's group, with a Mouse ID column matching the recording names. Compare by offers its columns later on.":
        'La tabla con el grupo de cada animal, con una columna Mouse ID que coincida con los nombres de las grabaciones. Comparar por ofrece sus columnas más adelante.',
    'The three modes':
        'Los tres modos',
    'The windows must be longer than 0 s.':
        'Las ventanas deben durar más de 0 s.',
    'The windows must be numbers of seconds.':
        'Las ventanas deben ser números de segundos.',
    'The within side runs into the same wall as a Within design: no metadata column repeats per animal. Pick Between subjects and enable Condition comparison below to test a group factor together with the conditions in one model.':
        'El lado intrasujeto choca con el mismo límite que un diseño intrasujeto: ninguna columna de metadatos se repite por animal. Elige Entre sujetos y activa la comparación de condiciones de abajo para probar un factor de grupo junto con las condiciones en un solo modelo.',
    'The {step} step is still under construction.':
        'El paso {step} aún está en construcción.',
    'This file was not saved by {app}.':
        'Este archivo no se guardó con {app}.',
    "This project's per-animal table, produced by Pupil Analysis, loads automatically. It is the same table Statistical Analysis's Metadata step uses.":
        'La tabla por animal de este proyecto, generada por el análisis de pupila, se carga automáticamente. Es la misma tabla que usa el paso Metadatos del análisis estadístico.',
    "This project's per-animal table, produced by Pupil Analysis, loads automatically. Review the grouping columns below and edit them if needed.":
        'La tabla por animal de este proyecto, generada por el análisis de pupila, se carga automáticamente. Revisa las columnas de agrupación de abajo y edítalas si hace falta.',
    "The pupil_metrics_report.csv of this project, produced by Pupil "
    "Analysis: one row per animal and one column per condition and "
    "metric ({condition}_{metric}).":
        "El pupil_metrics_report.csv de este proyecto, producido por el "
        "análisis pupilar: una fila por animal y una columna por "
        "condición y medida ({condition}_{metric}).",
    'Thistle':
        'Cardo',
    'To compare the conditions ({conds}) instead, enable Condition comparison below. It does not need a Within or Mixed design at all.':
        'Para comparar en su lugar las condiciones ({conds}), activa la comparación de condiciones de abajo. No necesita en absoluto un diseño intrasujeto o mixto.',
    'Tomato':
        'Tomate',
    'Transformation':
        'Transformación',
    'Treatment':
        'Tratamiento',
    'Trials':
        'Ensayos',
    "Tukey's fences (IQR × 1.5)":
        'Vallas de Tukey (IQR × 1.5)',
    "Two volcano plots side by side: biological magnitude (log₂ fold change) and standardised effect size, both against the FDR-corrected q-value. Separates 'large' from 'reliable'.":
        "Dos gráficos volcán lado a lado: magnitud biológica (log₂ fold change) y tamaño del efecto estandarizado, ambos frente al valor q corregido por FDR. Distingue lo 'grande' de lo 'fiable'.",
    'Unbalanced designs':
        'Diseños desequilibrados',
    'Unchecking a section skips its figures and the computation behind them.':
        'Desmarcar una sección omite sus figuras y el cálculo que hay detrás.',
    'Up to three columns combine into one grouping (e.g. "Female · WT"), used to colour and split every figure.':
        'Hasta tres columnas se combinan en una agrupación (p. ej. "Female · WT"), que colorea y separa todas las figuras.',
    'Up to {k} animal(s) have no value in one of the conditions for some measurements (a missing recording, too few valid trials or a removed outlier) and would be left out of those repeated-measures tests.':
        'Hasta {k} animal(es) no tienen valor en alguna de las condiciones para algunas medidas (una grabación ausente, demasiados pocos ensayos válidos o un atípico eliminado) y quedarían fuera de esas pruebas de medidas repetidas.',
    'Use a colour like #1F77B4.':
        'Usa un color como #1F77B4.',
    'Use the same palette across strata':
        'Usar la misma paleta en todos los estratos',
    'Variables ranked by |effect| next to the distribution of all effects, split significant vs not. Answers whether this is a few-big-findings study or a many-small one.':
        'Variables ordenadas por |efecto| junto a la distribución de todos los efectos, separando significativos y no significativos. Indica si el estudio tiene pocos hallazgos grandes o muchos pequeños.',
    'Vermilion':
        'Bermellón',
    'Version':
        'Versión',
    'VisoPupil':
        'VisoPupil',
    'What each control on this step does and how to use it.':
        'Qué hace cada control de este paso y cómo usarlo.',
    'What it is not':
        'Qué no es',
    'What VisoPupil analyses':
        'Qué analiza VisoPupil',
    'What VisoPupil is':
        'Qué es VisoPupil',
    'Where results are written. VisoPupil never writes into the data folder, so an analysis can never overwrite its own inputs.':
        'Dónde se escriben los resultados. VisoPupil nunca escribe en la carpeta de datos, así que un análisis nunca puede sobrescribir sus propias entradas.',
    'Windows':
        'Ventanas',
    'Wine':
        'Vino',
    'with Trial as a factor':
        'con Trial como factor',
    'Within subject factor':
        'Factor intrasujeto',
    'Within subject factor (2nd)':
        'Factor intrasujeto (2.º)',
    'Within subjects':
        'Intrasujeto',
    'WORKFLOWS':
        'FLUJOS DE TRABAJO',
    'Workflows':
        'Flujos de trabajo',
    'Writing the report…':
        'Escribiendo el informe…',
    'Yellow-green':
        'Verde amarillento',
    'Yeo-Johnson':
        'Yeo-Johnson',
    'Z-score':
        'Puntuación z',
    'Z-score standardize':
        'Estandarizar (puntuación z)',
    '{animals} animals  ·  {m} measurement columns  ·  {g} grouping columns found':
        '{animals} animales  ·  {m} columnas de medidas  ·  {g} columnas de agrupación',
    '{app} analysis':
        'Análisis de {app}',
    '{a} of {n} recordings analysed':
        '{a} de {n} grabaciones analizadas',
    '{design} design on {factors}':
        'Diseño {design} sobre {factors}',
    '{field} is out of range.':
        '{field} está fuera de rango.',
    '{field} must be a number.':
        '{field} debe ser un número.',
    '{k} significant after FDR correction':
        '{k} significativas tras la corrección FDR',
    '{n} animal':
        '{n} animal',
    '{n} animals':
        '{n} animales',
    '{n} columns found, not editable here.':
        '{n} columnas encontradas; aquí no se editan.',
    '{n} failed (see the report)':
        '{n} fallidas (ver el informe)',
    '{n} figure written.':
        '{n} figura generada.',
    '{n} figures written.':
        '{n} figuras generadas.',
    '{n} measurement tested':
        '{n} medida probada',
    '{n} measurements':
        '{n} medidas',
    '{n} measurements can be compared across the conditions each animal was recorded under ({conds}), as repeated measures. Works with or without a factor picked above.':
        '{n} medidas pueden compararse entre las condiciones bajo las que se registró cada animal ({conds}), como medidas repetidas. Funciona con o sin un factor elegido arriba.',
    '{n} measurements tested':
        '{n} medidas probadas',
    '{n} metric columns found; each metric becomes its own figure on the next step, across its conditions.':
        'Se encontraron {n} columnas de métricas; cada métrica será su propia figura en el paso siguiente, a lo largo de sus condiciones.',
    '{n} not analysed (see the report)':
        '{n} sin analizar (ver el informe)',
    '{n} recording':
        '{n} grabación',
    '{n} recordings':
        '{n} grabaciones',
    '{rows} rows  ·  {cols} columns':
        '{rows} filas  ·  {cols} columnas',
    '{v} of {t} trials valid':
        '{v} de {t} ensayos válidos',
    '× dark 99th percentile':
        '× percentil 99 de la oscuridad',
    '× MAD':
        '× MAD',
    'Up to three metadata columns combine into one grouping (e.g. "WT · Female") that colours the animals in the group curves and the report; Treatment, from the file names, is compared alone. Statistical Analysis and Plots start from the same choice, and every metadata column is carried into the per-animal table for them.':
        'Hasta tres columnas de metadatos se combinan en una agrupación (p. ej. "WT · Female") que colorea a los animales en las curvas de grupo y en el informe; Treatment, de los nombres de archivo, se compara solo. Análisis estadístico y Gráficos parten de la misma elección, y todas las columnas de metadatos pasan a la tabla por animal para ellos.',
    'Draws the group curves and their heatmaps separately for each level of this column, one subfolder per level.':
        'Dibuja las curvas de grupo y sus mapas de calor por separado para cada nivel de esta columna, una subcarpeta por nivel.',
    'One swatch per group. Click a swatch to open the colour picker.':
        'Una muestra por grupo. Haz clic en una muestra para abrir el selector de color.',
    'No metadata column varies, so every animal is drawn as one group.':
        'Ninguna columna de metadatos varía, así que todos los animales se dibujan como un solo grupo.',
    "Pick the metadata columns that group and colour the animals in the curves and the report, optionally split the figures by another column, choose each group's colour, then run.":
        'Elige las columnas de metadatos que agrupan y colorean a los animales en las curvas y el informe, separa opcionalmente las figuras por otra columna, elige el color de cada grupo y ejecuta.',
    "Up to three metadata columns combine into one grouping, named by "
    "their values (\"WT · Female\"), which groups the animals in the group "
    "curves and the report; Treatment, read from the file names, is "
    "compared alone. Statistical Analysis and Plots start from the same "
    "grouping, and every metadata column is carried into the per-animal "
    "table.":
        "Hasta tres columnas de metadatos se combinan en una agrupación, "
        "nombrada por sus valores (\"WT · Female\"), que agrupa los "
        "animales en las curvas de grupo y en el informe; Treatment, "
        "leído de los nombres de archivo, se compara por separado. "
        "Análisis estadístico y Gráficos parten de la misma agrupación, "
        "y todas las columnas de metadatos se trasladan a la tabla por "
        "animal.",
    'Draws the group curves and their heatmaps separately for each level of this column, in one subfolder per level.':
        'Dibuja las curvas de grupo y sus mapas de calor por separado para cada nivel de esta columna, en una subcarpeta por nivel.',
    'One swatch per group; with Split by, one palette for every stratum or one per stratum. Click a swatch to open the colour picker.':
        'Una muestra por grupo; con Separar por, una paleta para todos los estratos o una por estrato. Haz clic en una muestra para abrir el selector de color.',
    'Leave missing':
        'Dejar vacíos',
    'Leave missing.':
        'Dejar vacíos.',
    "Nothing is filled in: every test uses the values that exist, and the mixed models keep an animal with a missing value without inventing one. A filled-in value would shrink the group's variance and make the tests too optimistic.":
        'No se rellena nada: cada test usa los valores que existen, y los modelos mixtos conservan un animal al que le falta un valor sin inventarlo. Un valor rellenado reduciría la varianza del grupo y haría los tests demasiado optimistas.',
    'Values are tested on their own scale. A single-factor comparison switches to a non-parametric test (Mann-Whitney, Kruskal-Wallis) when a group fails normality; the mixed models check their residuals instead, and the report and stats_summary.csv say when a log or Box-Cox transform would suit a measurement better.':
        'Los valores se prueban en su propia escala. Una comparación de un solo factor pasa a un test no paramétrico (Mann-Whitney, Kruskal-Wallis) cuando un grupo no es normal; los modelos mixtos comprueban en cambio sus residuos, y el informe y stats_summary.csv indican cuándo una transformación logarítmica o Box-Cox se ajustaría mejor a una medida.',
    'Sensitivity':
        'Sensibilidad',
    "Each test's effect against the smallest effect it could detect with 80 % power, both as Cohen's f: says which non-significant results could not have seen a moderate effect.":
        'El efecto de cada test frente al efecto más pequeño que podía detectar con un 80 % de potencia, ambos como f de Cohen: indica qué resultados no significativos no habrían podido ver un efecto moderado.',
    "Family coherence": "Coherencia de familias",
    "For each measurement recorded across a series of levels, the fold change between two groups at every level: whether the effect keeps one direction across the series.":
        "Para cada medida registrada a lo largo de una serie de niveles, el cambio relativo entre dos grupos en cada nivel: si el efecto mantiene una misma dirección en toda la serie.",
    "{n} measurements were recorded at each light of one condition; Trial compares them across the lights, as repeated measures. Works with or without a factor picked above.":
        "{n} medidas se registraron en cada luz de una única condición; Ensayo las compara entre las luces, como medidas repetidas. Funciona con o sin un factor elegido arriba.",
}

PATTERNS = [
    ('no protocol\\.json \\(VisoPupil Station 1\\.0\\.0\\): the thesis PLR protocol is assumed',
     'sin protocol.json (VisoPupil Station 1.0.0): se asume el protocolo PLR de la tesis'),
    ("No stimulus_timing\\.csv: every recording uses the protocol's nominal times\\.",
     'Sin stimulus_timing.csv: todos los registros usan los tiempos nominales del protocolo.'),
    ('listed in videos_manifest\\.csv but its raw CSV is missing',
     'aparece en videos_manifest.csv pero falta su CSV de MEYE'),
    ('has a raw CSV but no row in videos_manifest\\.csv; left out',
     'tiene CSV de MEYE pero ninguna fila en videos_manifest.csv; se deja fuera'),
    ("named in the protocol's exclusions but not in this folder",
     'nombrado en las exclusiones del protocolo pero no está en esta carpeta'),
    ('excluded trial (.+) is outside (.+); the exclusion is ignored',
     'el ensayo excluido {0} está fuera de {1}; se ignora la exclusión'),
    ('name not recognised \\((.+)\\); left out',
     'nombre no reconocido ({0}); se deja fuera'),
    ('no frame rate in videos_manifest\\.csv; left out',
     'sin frecuencia de fotogramas en videos_manifest.csv; se deja fuera'),
    ('n_frames_raw is (.+) in the manifest but the raw CSV has (.+) rows; left out',
     'n_frames_raw es {0} en el manifiesto pero el CSV tiene {1} filas; se deja fuera'),
    ('stimulus_timing\\.csv has (.+) rows for it instead of (.+); nominal times are used',
     'stimulus_timing.csv tiene {0} filas para él en lugar de {1}; se usan los tiempos nominales'),
    ('The station chose between original and CLAHE with filters (.+); VisoPupil applies (.+)\\.',
     'La estación eligió entre original y CLAHE con los filtros {0}; VisoPupil aplica {1}.'),
    ('Cannot read the folder: (.+)',
     'No se puede leer la carpeta: {0}'),
    ('protocol\\.json: (.+)',
     'protocol.json: {0}'),
    ('The folders use different protocols and cannot be combined (.+)',
     'Las carpetas usan protocolos distintos y no pueden combinarse {0}'),
    ('Analysing · (.+)',
     'Analizando · {0}'),
    ('Level families · (.+)',
     'Familias de niveles · {0}'),
    ('Preprocessing · (.+)',
     'Preprocesando · {0}'),
    ('Processing · (.+)',
     'Procesando · {0}'),
    ('Plotting · (.+)',
     'Graficando · {0}'),
]
