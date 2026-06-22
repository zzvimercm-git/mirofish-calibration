# Casi — la parte noiosa che ti salva i mesi

Ogni `.yaml` (tranne i `template: true`) è un caso reale: uno stimolo storico + la sua reazione VERA, già nota.

## Regole d'oro
1. **Ground truth onesta.** La reazione reale la ricavi a mano: coverage stampa, il thread reale, i commenti veri. Non inventarla.
2. **`post_cutoff: true` quando puoi.** Se il fatto è precedente al cutoff del modello, il LLM potrebbe *ricordare* l'esito invece di prevederlo → stai misurando memoria, non predizione. Preferisci casi recenti/oscuri, o strippa i riferimenti identificativi dallo `stimulus`.
3. **5 casi danno segnale, non significatività.** Bastano per il GO/NO-GO iniziale. Non illuderti che siano statistica.

## Schema
```yaml
id: case_xx_nome
date: "2026-05-01"
post_cutoff: true        # il fatto è dopo il cutoff del modello?
stimulus: |
  Il testo del documento/annuncio/tweet dato in input al predictor.
ground_truth:
  sentiment: positive|negative|mixed   # la reazione REALE complessiva
  magnitude: 0.0                       # 0-1: quanto è REALMENTE esploso/passato inosservato
  objections:                          # le obiezioni/temi REALI emersi
    - "..."
    - "..."
```

Parti copiando `case_01_template.yaml`. `case_00_demo.yaml` è solo per far girare l'harness subito: **sostituiscilo** con un caso vero.
