**Asunto:** Manuscrito v4 para Scientific Reports — revisión y datos de autores

Hola Unai,

Te escribo con novedades del artículo. Después de la ronda interna de revisión decidimos cambiar de journal: en lugar de Quantum Information Processing vamos a enviarlo a **Scientific Reports** (Nature Portfolio, Q1 en Scimago, open access; la cuota de publicación corre por nuestra cuenta). Reestructuré el manuscrito al formato de la revista (Introducción / Resultados / Discusión / Métodos, con Información Suplementaria aparte) sin cambiar ningún número ni resultado. Te adjunto:

- `main_scirep.pdf` (en el repo, `paper/main.pdf`) — texto principal (~4,200 palabras, 5 figuras, 3 tablas)
- `supplement_scirep.pdf` (`paper/supplement.pdf`) — Información Suplementaria (9 tablas, 3 figuras)
- `scirep_manuscript_overleaf.zip` — fuente LaTeX completa, por si prefieres comentar directo en Overleaf (te puedo compartir el proyecto)

Todo sigue en el repositorio (`davidethhh/pqk_pruning`, commit más reciente de `main`): cada número del texto se regenera desde los conteos crudos con los scripts de `paper/`, y `check_claims.py` verifica 81 afirmaciones contra los datos.

**Lo que más te interesa revisar**

1. **La sección de hardware (Resultados, "Pruning yields a sub-kernel that the hardware reproduces" y "Accuracy is unchanged…", Tabla 1).** Es tu experimento en `ibm_basquecountry`. Revisa sobre todo que la descripción del protocolo en Métodos ("Hardware protocol") sea fiel a lo que corriste: diseño congelado, circuitos de verificación de lectura por job, snapshots de calibración, 1,000 shots. Si hay algún detalle del procedimiento en Mondragon que esté mal descrito, dímelo.

2. **La nueva subsección "Where the non-readout attenuation sits: one scrambled qubit" y la Tabla 3.** Es el resultado nuevo desde la última versión que viste: en las cuatro cadenas ruidosas de tres dispositivos, la atenuación que el modelo de lectura no explica tiene la firma de un solo qubit "revuelto" que actúa a través del soporte de Heisenberg de cada observable. De ahí sale un selector solo con calibración ($W_H$) que sube la cadena de 12 qubits de 0.85 a 0.97. Quiero tu opinión sobre si la interpretación física te convence o si la estamos sobrevendiendo.

3. **La Discusión.** Está escrita con las limitaciones de frente (el kernel podado es un kernel distinto, a 6 qubits equivale a tirar los dos peores qubits, la precisión no cambia). Si crees que algo está mal calibrado en tono, avísame.

**Lo que necesito de tu lado**

- Nombres completos, afiliaciones y ORCID de todos los autores de Mondragon, y el orden en que quieren aparecer.
- Texto de financiamiento (proyecto, número de subvención) y agradecimientos que deban ir de su lado.
- Confirmación de que no hay conflicto de intereses que declarar.
- Scientific Reports pide una declaración de contribuciones por autor (estilo CRediT). Te propongo un borrador en el PDF (sección "Author contributions"); corrígelo como veas.

Nota aparte: estoy preparando una prueba prospectiva pequeña del selector $W_H$ en mi cuenta abierta de IBM (10 min/mes en Heron r2), con el diseño pre-registrado antes de correr nada. No depende de ustedes ni retrasa el envío; si sale, se agrega un párrafo y una fila a la Tabla 3.

Si te viene bien, ¿podríamos tener tus comentarios en dos semanas? Con eso cerramos y enviamos. Cualquier duda, me dices.

Saludos,
David
