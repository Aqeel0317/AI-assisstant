async function handlePaperAction(paperId, action, question = null) {
    const resultBox = document.getElementById('result-' + paperId);
    if (!resultBox) {
        console.error('Result box not found for paperId:', paperId);
        return;
    }
    resultBox.innerHTML = 'Processing...';
    let url = '';
    let fetchOptions = {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
    };

    if (action === 'summarize') {
        url = `/api/summarize/${paperId}`;
    } else if (action === 'ask') {
        if (!question || question.trim() === "") {
            resultBox.innerHTML = '<p class="error">Please enter a question.</p>';
            return;
        }
        url = `/api/ask/${paperId}`;
        fetchOptions.body = JSON.stringify({ question: question });
    } else {
        resultBox.innerHTML = '<p class="error">Unknown action.</p>';
        return;
    }

    try {
        const response = await fetch(url, fetchOptions);
        const data = await response.json();
        if (data.error) {
            resultBox.innerHTML = `<p class="error">Error: ${data.error}</p>`;
        } else {
            // Simple text display, might need markdown parsing for better formatting if LLM returns markdown
            const formattedResult = (data.result || 'Completed.').replace(/\n/g, '<br>');
            resultBox.innerHTML = `<p>${formattedResult}</p>`;
        }
    } catch (err) {
        console.error('Request failed:', err);
        resultBox.innerHTML = `<p class="error">Request failed: ${err}. Check console for details.</p>`;
    }
}