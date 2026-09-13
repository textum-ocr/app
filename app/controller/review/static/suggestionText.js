/**
 * data constists of the original text and the JSON from the LLM with suggestions for each error word
 */
// const data_ = {
//     text: 'Gestern hatte meine Frau Geburtstag, ein Grund mehr, in Urlaub zu- rÜckzukehren. Dummerweise muß ich ausgerechnet heute nach Brüssel, denn gegen Mittag muß ich am Bon Marché sein. Danach treffe ich mich um halb zwei mit meinem Cousin am Square ==Ambiorix==, und dann um zwei mit Alphonse, dem ==Bataillonskommandanten==, den ich letzten Donnerstag zum ersten Mal getroffen habe, und mit dem ich dieses Treffen vereinbart habe, um in engeren Kontakt zu kommen. Und da ich für kommenden Montag (Ostern) Urlaub nehmen möchte, war der Urlaub gestern ==erschummelt==. Ich verlasse ==Herchies== gegen 7 Uhr mit einem schlechten GefUhl, denn meine Frau hatte gestern abend unbedingt darauf bestanden, ich solle nicht nach Brüssel arbeiten gehen. Nur mit ==MUhe== konnte ich sie Überzeugen, daß dort keine ==grßßere== Gefahr bestÜnde als an- derswo (mit umso mehr ==MUhe==, als man mich selbst nicht davon hatte Überzeugen können und ich Brüssel nie gemocht hatte). Außerdem hatte meine Frau heute morgen, gerade bevor sie aufstand, nichts besseres zu sagen gehabt - sicher ohne darüber nachzudenken - als: "Jetzt ist Schluß damit, zu zweit zu schlafen, Milou". Ich hatte nichts darauf geantwortet, da ich mir sagte, für sie hätten diese Worte nicht dieselbe Bedeutung, aber später konnte ich diesen Satz nicht mehr aus meinen Gedanken verbannen.',
//     errors: [
//         {
//             index: 1,
//             error: "rÜckzukehren",
//             suggestions: [
//                 ["zurückzukehren", 95],
//                 ["zurückkehren", 5],
//             ],
//         },
//         {
//             index: 2,
//             error: "Ambiorix",
//             suggestions: [["Ambiorix", 100]],
//         },
//         {
//             index: 3,
//             error: "Bataillonskommandanten",
//             suggestions: [
//                 ["Bataillonskommandanten", 90],
//                 ["Bataillonsbefehlshaber", 10],
//                 ["Bataillonsmann", 5],
//                 ["Bataillonskollege", 3],
//             ],
//         },
//         {
//             index: 4,
//             error: "erschummelt",
//             suggestions: [
//                 ["verschummelt", 50],
//                 ["erschummelt", 50],
//             ],
//         },
//         {
//             index: 5,
//             error: "Herchies",
//             suggestions: [["Herchies", 100]],
//         },
//         {
//             index: 6,
//             error: "GefUhl",
//             suggestions: [["Gefühl", 100]],
//         },
//         {
//             index: 7,
//             error: "abend",
//             suggestions: [
//                 ["Abend", 100],
//                 ["Xabende", 5],
//                 ["Aben", 3],
//                 ["aend", 3],
//                 ["Nacht", 3],
                
//             ],
//         },
//         {
//             index: 8,
//             error: "MUhe",
//             suggestions: [
//                 ["Mühe", 90],
//                 ["Muhe", 10],
//             ],
//         },
//         {
//             index: 9,
//             error: "Überzeugen",
//             suggestions: [
//                 ["überzeugen", 95],
//                 ["überzeugen", 5],
//             ],
//         },
//         {
//             index: 10,
//             error: "grßßere",
//             suggestions: [["größere", 100]],
//         },
//         {
//             index: 11,
//             error: "bestÜnde",
//             suggestions: [
//                 ["bestünde", 95],
//                 ["bestünde", 5],
//             ],
//         },
//         {
//             index: 12,
//             error: "MUhe",
//             suggestions: [
//                 ["Mühe", 90],
//                 ["Muhe", 10],
//             ],
//         },
//         {
//             index: 13,
//             error: "Überzeugen",
//             suggestions: [
//                 ["überzeugen", 95],
//                 ["überzeugen", 5],
//             ],
//         },
//     ],
// };

function cleanSuggestions(data) {
    return data.errors.map((entry) => {
        const map = new Map();

        for (const [word, score] of entry.suggestions) {
            if (map.has(word)) {
                map.set(word, map.get(word) + score);
            } else {
                map.set(word, score);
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
 * @returns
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
                console.log(word + "is not included in the text");
                continue;
            }
            console.log(word + "was not found in the text in the given order");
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
 * @returns results (an array with different text versions including different suggested words for errors in the original text)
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

            // if word is not marked but has suggestions
            else if (hasSuggestion && normalSlice === originalWord) {
                const replacement = err.suggestions[i][0];
                const confidence = err.suggestions[i][1];

                newText =
                    newText.slice(0, err.startIndex) +
                    replacement +
                    "&nbsp;(" +
                    confidence +
                    ")" +
                    newText.slice(err.endIndex);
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

        const hasDoubleMarker =
            text.slice(startIndex - 2, startIndex) === "==" &&
            text.slice(endIndex, endIndex + 2) === "==";

        if (!hasDoubleMarker) {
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

    // generate texts with the suggestions and safe it in the suggestionTexts array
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

    console.log(originaltext)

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

    document.getElementById("save").addEventListener("click", async () => {
        const map = traviz.variantMap;
        const customs = traviz.customVariantText;
        const selections = traviz.variantSelection;

        const wordsPerLine = lines.map(line => line.length);

        for (const [index, variations] of Object.entries(map)) {
            const word = customs[index]
                ? customs[index]
                : variations[
                    (index in selections)
                        ? selections[index]
                        : 0
                  ].token;
            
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

            lines[lineIndex][wordIndex - count] = word.replace(/\s\(\d{1,3}\)$/, "");
        }
        
        await fetch(endpoint, {
            method: "post",
            body: JSON.stringify({
                lines: lines.map(line => line.join(" "))
            })
        });

        window.close();
    });
})();
