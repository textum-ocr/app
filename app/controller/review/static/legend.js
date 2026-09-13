const legendHTML = ` <div class="legend">
    <h3>Legende</h3>

    <div class="legend-item">
        <div class="legend-color orig"></div>
        <span>Originaltext</span>
    </div>

    <div class="legend-item">
        <div class="legend-color wordlist"></div>
        <span>Fehler anhand statischer Wortliste</span>
    </div>

    <div class="legend-item">
        <div class="legend-color llm"></div>
        <span>Fehler laut LLM</span>
    </div>
   <div class="legend-item">
        <div class="confidence-scale">
            <div class="legend-color alt-high"></div>
            <div class="legend-color alt-mid"></div>
            <div class="legend-color alt-low"></div>
        </div>
        <span>
            Alternativvorschläge (dunkel = höchste, hell = niedrigste Confidence)
        </span>
    </div>
</div>
`;
