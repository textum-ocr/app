/**
 * JSON structure:
*   [
        {
            "index": 1,
            "error": "...",
            "suggestions": [
            ["...", XX],
            ["...", XX]
            ]
        },
        {
            "index": 2,
            "error": "...",
            "suggestions": [
            ["...", XX],
            ["...", XX]
            ]
        }
    ]
 * 
 * @param {JSON} data 
 * @returns array that contains the cleaned suggestion for each error word
 */
function cleanSuggestions(data) {
    return data.errors.map((entry) => {
        const map = new Map();

        for (const [word, score] of entry.suggestions) {
            const cleanedWord = word.replace(/ /g, "&nbsp;");

            if (map.has(cleanedWord)) {
                map.set(cleanedWord, map.get(cleanedWord) + score);
            } else {
                map.set(cleanedWord, score);
            }
        }

        const cleanedSuggestions = Array.from(map.entries()).sort(
            (a, b) => {
                const scoreDiff = b[1] - a[1];
                if (scoreDiff !== 0) {
                    return scoreDiff;
                }
                return a[0].localeCompare(b[0]);
            },
        );

        return {
            ...entry,
            suggestions: cleanedSuggestions,
        };
    });
}

/**
 * @param {String} text
 * @param {Array} data
 * @returns array that contains the added indices for each error word
 */

function addIndices(text, data) {
    const results = [];

    // last position of a word found in order
    let searchStart = 0;

    for (let i = 0; i < data.length; i++) {
        const err = data[i];
        const word = err.error;

        // search after searchStart
        let firstIndex = text.indexOf(word, searchStart);

        // mark whether found in order
        let foundInOrder = true;

        // if the word is not after the searchStart, search before
        if (firstIndex === -1) {
            foundInOrder = false;

            firstIndex = text.indexOf(word);

            // is not in the text
            if (firstIndex === -1) {
                console.log(word + " is not included in the text");
                continue;
            }
            console.log(word + " was not found in the text in the given order");
        }

        // next valid word
        let boundary = text.length;

        for (let j = i + 1; j < data.length; j++) {
            const nextWord = data[j].error;

            const nextIndex = text.indexOf(nextWord, firstIndex + word.length);

            // valid only if actually after word
            if (nextIndex !== -1) {
                boundary = nextIndex;
                break;
            }
        }

        // collect all occurrences between current word and boundary
        // agreed to take all these words into account
        let currentIndex = firstIndex;

        let lastMatchIndex = firstIndex;

        while (currentIndex !== -1 && currentIndex < boundary) {
            results.push({
                ...err,
                startIndex: currentIndex,
                endIndex: currentIndex + word.length,
            });

            lastMatchIndex = currentIndex;

            currentIndex = text.indexOf(word, currentIndex + word.length);
        }

        // update searchStart only if the word was found in order
        if (foundInOrder) {
            searchStart = lastMatchIndex + word.length;
        }
    }
    results.sort((a, b) => a.startIndex - b.startIndex);

    return results;
}

/**
 *
 * @param {String} text
 * @param {Array} enrichedData
 * @returns array with different text versions including different suggested words for errors in the original text
 */
function generateTexts(text, enrichedData) {
    //maximal number of entries in the suggestions array
    const maxSuggestions = Math.max(
        ...enrichedData.map((err) => err.suggestions.length),
    );

    const results = [];

    for (let i = 0; i < maxSuggestions; i++) {
        let newText = text;

        const sortedErrors = [...enrichedData].sort(
            (a, b) => b.startIndex - a.startIndex,
        );

        for (const err of sortedErrors) {
            const originalWord = err.error;

            // ===word===
            const tripleMarkedText = `===${originalWord}===`;

            // ==word==
            const doubleMarkedText = `==${originalWord}==`;

            const tripleMarkedSlice = newText.slice(
                err.startIndex - 3,
                err.endIndex + 3,
            );

            const doubleMarkedSlice = newText.slice(
                err.startIndex - 2,
                err.endIndex + 2,
            );

            const normalSlice = newText.slice(err.startIndex, err.endIndex);

            const isTripleMarked = tripleMarkedSlice === tripleMarkedText;

            const isDoubleMarked =
                !isTripleMarked && doubleMarkedSlice === doubleMarkedText;

            const hasSuggestion = i < err.suggestions.length;

            // if word is marked and has suggestions
            if (hasSuggestion && (isTripleMarked || isDoubleMarked)) {
                const replacement = err.suggestions[i][0];
                const confidence = err.suggestions[i][1];

                const markerLength = isTripleMarked ? 3 : 2;

                newText =
                    newText.slice(0, err.startIndex - markerLength) +
                    replacement +
                    "&nbsp;(" +
                    confidence +
                    ")" +
                    newText.slice(err.endIndex + markerLength);
            }
            else if (hasSuggestion  && normalSlice === originalWord) {
                const replacement = err.suggestions[i][0];
                console.log(originalWord + " is not included in the text, suggestion was " + replacement);
                continue;
            }
            // no suggestions -> change nothing
        }
        results.push(newText);
    }

    return results;
}

function addMarkersToText(text, enrichedData) {
    const sortedErrors = [...enrichedData].sort(
        (a, b) => b.startIndex - a.startIndex,
    );

    sortedErrors.forEach((err) => {
        const { startIndex, endIndex } = err;

        const hasDoubleMarkerInFront =
            text.slice(startIndex - 2, startIndex) === "=="; 
        const hasDoubleMarkerAtTheEnd =
            text.slice(endIndex, endIndex + 2) === "==";

        if (!hasDoubleMarkerInFront && !hasDoubleMarkerAtTheEnd) {
            const word = text.slice(startIndex, endIndex);

            text =
                text.slice(0, startIndex) +
                `===${word}===` +
                text.slice(endIndex);
        }
    });
    return text;
}

(async () => {
    window.appState = {
        suggestionTexts: [],
        originaltext: ""
    };

    const id = new URLSearchParams(window.location.search).get("id");
    
    const endpoint = `http://localhost:8080/job?id=${id}`;

    let { lines, page_id, suggestions } = await fetch(endpoint).then(response => response.json());

    document.getElementById("page-id").innerText = page_id + 1;

    const data = {
        text: lines.join(" "),
        errors: JSON.parse(suggestions.replace(/^```json/, "").replace(/```/, ""))
    }

    lines = lines.map(line => line.split(" "));

    // clean suggestifons in the data (delete duplicates, sort by confidence value)
    const cleanedData = cleanSuggestions(data);
        
    // add indices for start and end of the original word to the data
    const enrichedData = addIndices(data.text, cleanedData);

    // add markers to the original text to mark error words recognized by the llm
    const enrichedText = addMarkersToText(data.text, enrichedData);
    window.appState.originaltext = enrichedText;

    const enrichedData2 = addIndices(enrichedText, cleanedData);

    // generate texts with the suggestions and save it in the suggestionTexts array
    window.appState.suggestionTexts = generateTexts(enrichedText, enrichedData2);

    var traviz = new TRAViz("TRAVizContainerDiv", {
        startAndEnd: false,
        normalize: false,
        lineBreaks: true,
        lineNumbering: true, //default: true
        connectionType: "majority",
        majorityPercentage: 0.3,
    });

    let originaltext = window.appState.originaltext;

    //use 3 copies of the original text so that TRAViz's majority visualization works 
    let visualizationData = [
        {
            edition: "Original",
            text: originaltext,
        },
        {
            edition: "Original2",
            text: originaltext,
        },
        {
            edition: "Original3",
            text: originaltext,
        },
    ];

    console.log(window.appState, JSON.parse(JSON.stringify(lines)));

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

    //save changes
    document.getElementById("save").addEventListener("click", async () => {
        const map = traviz.variantMap;
        const customs = traviz.customVariantText;
        const selections = traviz.variantSelection;

        const wordsPerLine = lines.map(line => line.length);

        for (const [index, variations] of Object.entries(map)) {
            if (!(index in customs) && !(index in selections))
                continue;

            const word = index in customs
                ? customs[index]
                : variations[selections[index]].token;
                              
            const wordIndex = index - 1;
            let lineIndex = 0;
            let count = 0;

            while (
                lineIndex < wordsPerLine.length - 1 &&
                wordIndex >= count + wordsPerLine[lineIndex]
            ) {
                count += wordsPerLine[lineIndex];
                lineIndex++;
            }

            lines[lineIndex][wordIndex - count] = word.replace(/\s\(\d{1,3}\)/, "");
        }

        await fetch(endpoint, {
            method: "post",
            body: JSON.stringify({
                lines: lines.map(line => line.join(" ").replaceAll(/\u00A0/g, " "))
            })
        });

        window.close();
    });
})();
