document.addEventListener('DOMContentLoaded', () => {
    // -------------------------------------------------------------
    // DOM Elements
    // -------------------------------------------------------------
    const fileInput = document.getElementById('file-input');
    
    // Screens
    const welcomeScreen = document.getElementById('welcome-screen');
    const welcomeDropZone = document.getElementById('welcome-drop-zone');
    const welcomeUploadStatus = document.getElementById('welcome-upload-status');
    const welcomeStatusText = document.getElementById('welcome-status-text');
    
    const chatInterface = document.getElementById('chat-interface');
    const chatMessages = document.getElementById('chat-messages');
    const chatHeaderDocName = document.getElementById('chat-header-doc-name');
    const clearChatBtn = document.getElementById('clear-chat-btn');
    
    // Sidebar Elements
    const sidebarDocCard = document.getElementById('sidebar-doc-card');
    const sidebarUploadBox = document.getElementById('sidebar-upload-box');
    const sidebarDocName = document.getElementById('sidebar-doc-name');
    const sidebarDocPages = document.getElementById('sidebar-doc-pages');
    const sidebarDocChunks = document.getElementById('sidebar-doc-chunks');
    const sidebarDocVectors = document.getElementById('sidebar-doc-vectors');
    const changeDocBtn = document.getElementById('change-doc-btn');
    const removeDocBtn = document.getElementById('remove-doc-btn');
    const newChatSidebarBtn = document.getElementById('new-chat-sidebar-btn');
    
    // Chat Form Elements
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const promptChips = document.getElementById('prompt-chips');

    // API Base URL
    const API_BASE = window.location.origin;

    // Session State
    let activeDocument = null;
    let conversationHistory = []; // list of { role: "user"|"assistant", content: str }

    // Initial Health Check & State Restoration
    checkHealthAndInit();

    // -------------------------------------------------------------
    // File Upload Handlers (Drag & Drop + File Selector)
    // -------------------------------------------------------------
    ['dragenter', 'dragover'].forEach(evt => {
        welcomeDropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            welcomeDropZone.classList.add('drag-over');
        });
    });

    ['dragleave', 'drop'].forEach(evt => {
        welcomeDropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            welcomeDropZone.classList.remove('drag-over');
        });
    });

    welcomeDropZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFileUpload(files[0]);
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
    });

    changeDocBtn.addEventListener('click', () => fileInput.click());

    // -------------------------------------------------------------
    // Chat Controls (New Chat & Remove Document)
    // -------------------------------------------------------------
    newChatSidebarBtn.addEventListener('click', startNewChatThread);
    clearChatBtn.addEventListener('click', startNewChatThread);

    removeDocBtn.addEventListener('click', async () => {
        if (confirm("Are you sure you want to remove the document and clear the vector database?")) {
            try {
                const res = await fetch(`${API_BASE}/document`, { method: 'DELETE' });
                const data = await res.json();
                activeDocument = null;
                conversationHistory = [];
                chatMessages.innerHTML = '';
                
                showWelcomeScreen();
                alert(data.message || "Document index removed.");
            } catch (err) {
                alert("Error clearing document index: " + err.message);
            }
        }
    });

    // -------------------------------------------------------------
    // Input Box Handlers & Keyboard Shortcuts
    // -------------------------------------------------------------
    chatInput.addEventListener('input', () => {
        // Auto-expand textarea
        chatInput.style.height = 'auto';
        chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
        
        // Enable/Disable Send button
        sendBtn.disabled = chatInput.value.trim().length === 0;
    });

    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (chatInput.value.trim().length > 0) {
                chatForm.dispatchEvent(new Event('submit'));
            }
        }
    });

    // Suggestion Chips Click
    promptChips.addEventListener('click', (e) => {
        const chip = e.target.closest('.chip-btn');
        if (chip) {
            const promptText = chip.getAttribute('data-prompt');
            if (promptText) {
                submitUserQuestion(promptText);
            }
        }
    });

    // Form Submit Handler
    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const text = chatInput.value.trim();
        if (text) {
            submitUserQuestion(text);
        }
    });

    // -------------------------------------------------------------
    // File Upload Functionality
    // -------------------------------------------------------------
    async function handleFileUpload(file) {
        if (!file.name.toLowerCase().endsWith('.pdf')) {
            alert("Please select a valid .pdf document.");
            return;
        }

        welcomeUploadStatus.classList.remove('hidden');
        welcomeStatusText.textContent = `Processing '${file.name}' across all pages... Extracting & embedding...`;

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch(`${API_BASE}/upload`, {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.detail || "Failed to process PDF.");
            }

            activeDocument = {
                filename: result.filename,
                pages: result.page_count,
                chunks: result.chunk_count,
                vectors: result.stored_count
            };

            // Transition to Chat Interface
            showChatInterface();
            
            // Add initial welcome assistant message
            appendAssistantMessage(
                `✓ Document **"${result.filename}"** indexed successfully (${result.page_count} pages, ${result.chunk_count} chunks stored in ChromaDB).\n\nYou can now ask any question about the contents of this document.`,
                []
            );

        } catch (err) {
            alert(`Upload Failure: ${err.message}`);
        } finally {
            welcomeUploadStatus.classList.add('hidden');
            fileInput.value = '';
        }
    }

    // -------------------------------------------------------------
    // Question Submission & Response Stream
    // -------------------------------------------------------------
    async function submitUserQuestion(questionText) {
        // Reset input box
        chatInput.value = '';
        chatInput.style.height = 'auto';
        sendBtn.disabled = true;

        // 1. Append User Message to UI
        appendUserMessage(questionText);
        
        // Add to history
        conversationHistory.push({ role: 'user', content: questionText });

        // 2. Append Typing / Thinking Indicator
        const typingId = appendTypingIndicator();
        scrollToBottom();

        try {
            // 3. Send query + conversation history to FastAPI backend
            const response = await fetch(`${API_BASE}/ask`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question: questionText,
                    history: conversationHistory
                })
            });

            const data = await response.json();

            // Remove typing indicator
            removeTypingIndicator(typingId);

            if (!response.ok) {
                throw new Error(data.detail || "Error generating response.");
            }

            const answer = data.answer || "I couldn't find the answer in the uploaded document.";
            const sources = data.sources || [];

            // 4. Append Assistant Response Message with Sources
            appendAssistantMessage(answer, sources);
            
            // Add to history
            conversationHistory.push({ role: 'assistant', content: answer });

        } catch (err) {
            removeTypingIndicator(typingId);
            appendAssistantMessage(`Sorry, I couldn't generate an answer right now: ${err.message}`, []);
        } finally {
            scrollToBottom();
        }
    }

    // -------------------------------------------------------------
    // UI Rendering Helpers for Chat Messages
    // -------------------------------------------------------------
    function appendUserMessage(text) {
        const row = document.createElement('div');
        row.className = 'message-row user-row';
        row.innerHTML = `
            <div class="message-avatar">👤</div>
            <div class="message-content">
                <div class="message-bubble">${escapeHtml(text)}</div>
            </div>
        `;
        chatMessages.appendChild(row);
        scrollToBottom();
    }

    function appendAssistantMessage(text, sources = []) {
        const row = document.createElement('div');
        row.className = 'message-row assistant-row';

        let sourcesHtml = '';
        if (sources && sources.length > 0) {
            const sourceItems = sources.map((src, i) => {
                const pageNum = src.metadata ? src.metadata.page : 'N/A';
                const simScore = (src.similarity * 100).toFixed(1);
                return `
                    <div class="source-chunk-card">
                        <div class="source-meta">
                            <span>Page ${pageNum} • Chunk #${i + 1} (${src.chunk_id})</span>
                            <span>Relevance: ${simScore}%</span>
                        </div>
                        <div class="source-excerpt">${escapeHtml(src.text)}</div>
                    </div>
                `;
            }).join('');

            sourcesHtml = `
                <div class="message-sources">
                    <button class="sources-toggle-btn" onclick="toggleSourcesDrawer(this)">
                        <span>▼ View Sources (${sources.length} chunks from ChromaDB)</span>
                    </button>
                    <div class="sources-drawer hidden">
                        ${sourceItems}
                    </div>
                </div>
            `;
        }

        row.innerHTML = `
            <div class="message-avatar">✨</div>
            <div class="message-content">
                <div class="message-bubble">${formatMarkdownText(text)}</div>
                ${sourcesHtml}
            </div>
        `;

        chatMessages.appendChild(row);
        scrollToBottom();
    }

    function appendTypingIndicator() {
        const id = 'typing-' + Date.now();
        const row = document.createElement('div');
        row.id = id;
        row.className = 'message-row assistant-row';
        row.innerHTML = `
            <div class="message-avatar">✨</div>
            <div class="message-content">
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <span style="font-size:0.8rem; color:var(--text-muted); margin-left:6px;">Thinking...</span>
                </div>
            </div>
        `;
        chatMessages.appendChild(row);
        return id;
    }

    function removeTypingIndicator(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    // Toggle sources drawer per assistant message
    window.toggleSourcesDrawer = function(btn) {
        const drawer = btn.nextElementSibling;
        if (drawer) {
            drawer.classList.toggle('hidden');
        }
    };

    function startNewChatThread() {
        conversationHistory = [];
        chatMessages.innerHTML = '';
        if (activeDocument) {
            appendAssistantMessage(
                `Started a new chat thread for **"${activeDocument.filename}"**. Ask any question to begin!`,
                []
            );
        }
    }

    function showWelcomeScreen() {
        welcomeScreen.classList.remove('hidden');
        chatInterface.classList.add('hidden');
        sidebarDocCard.classList.add('hidden');
        sidebarUploadBox.classList.remove('hidden');
    }

    function showChatInterface() {
        welcomeScreen.classList.add('hidden');
        chatInterface.classList.remove('hidden');
        sidebarUploadBox.classList.add('hidden');
        sidebarDocCard.classList.remove('hidden');

        if (activeDocument) {
            sidebarDocName.textContent = activeDocument.filename;
            sidebarDocPages.textContent = activeDocument.pages;
            sidebarDocChunks.textContent = activeDocument.chunks;
            sidebarDocVectors.textContent = activeDocument.vectors;
            chatHeaderDocName.textContent = activeDocument.filename;
        }
    }

    async function checkHealthAndInit() {
        try {
            const res = await fetch(`${API_BASE}/health`);
            const data = await res.json();
            
            if (data.chroma_db && data.chroma_db.stored_chunks > 0) {
                activeDocument = {
                    filename: "Indexed Document",
                    pages: "N/A",
                    chunks: data.chroma_db.stored_chunks,
                    vectors: data.chroma_db.stored_chunks
                };
                showChatInterface();
                appendAssistantMessage("Welcome back! Your document is indexed in ChromaDB and ready for chat.", []);
            } else {
                showWelcomeScreen();
            }
        } catch (err) {
            showWelcomeScreen();
        }
    }

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function escapeHtml(str) {
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function formatMarkdownText(str) {
        let escaped = escapeHtml(str);
        // Simple bold formatting **text**
        escaped = escaped.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        // Simple code formatting `text`
        escaped = escaped.replace(/`(.*?)`/g, '<code style="background:#F4ECE1; padding:2px 6px; border-radius:4px;">$1</code>');
        return escaped;
    }
});
