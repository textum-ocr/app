var traviz = new TRAViz("TRAVizContainerDiv", {
    startAndEnd: false,
    normalize: false,
    lineBreaks: true,
    lineNumbering: true, //default: true
    connectionType: "majority",
    majorityPercentage: 0.2,
});

let originaltext = window.appState.originaltext;

let visualizationData = [
    {
        edition: "Original",
        text: originaltext,
    },
    {
        edition: "Original2",
        text: originaltext,
    },
];

for (let i = 0; i < window.appState.suggestionTexts.length; i++) {
    let text = window.appState.suggestionTexts[i];
    let visualizationText = {
        edition: "Vorschlag " + (i + 1),
        text: text,
    };
    visualizationData.push(visualizationText);
}

traviz.align(visualizationData);
traviz.visualize();
