require('dotenv').config();
const express = require('express');
const cors = require('cors');
const bodyParser = require('body-parser');
const fs = require('fs');
const path = require('path');
const { Client, LocalAuth } = require('whatsapp-web.js');
const qrcode = require('qrcode-terminal');
const Groq = require('groq-sdk');
const RAGEngine = require('./lib/rag');
const DatasetManager = require('./lib/dataset');

const app = express();
const PORT = process.env.PORT || 3001;

app.use(cors());
app.use(bodyParser.json());
app.use(bodyParser.urlencoded({ extended: true }));
app.use(express.static('public'));

const groq = new Groq({
    apiKey: process.env.GROQ_API_KEY
});

const ragEngine = new RAGEngine();
const datasetManager = new DatasetManager();

let client = null;
let qrCodeData = null;
let isReady = false;
let isCleaning = false;
let isInitializing = false;
const handledMessageIds = new Set();

const chatHistories = new Map();

const knowledgeFile = path.join(__dirname, 'knowledge.json');
const behaviorFile = path.join(__dirname, 'config', 'behavior.json');

if (!fs.existsSync(knowledgeFile)) {
    fs.writeFileSync(knowledgeFile, JSON.stringify({ keywords: {}, responses: {} }, null, 2));
}

function loadKnowledge() {
    try {
        const data = fs.readFileSync(knowledgeFile, 'utf8');
        return JSON.parse(data);
    } catch (error) {
        console.error('Error loading knowledge:', error);
        return { keywords: {}, responses: {} };
    }
}

function saveKnowledge(data) {
    try {
        fs.writeFileSync(knowledgeFile, JSON.stringify(data, null, 2));
        ragEngine.clearCache();
        return true;
    } catch (error) {
        console.error('Error saving knowledge:', error);
        return false;
    }
}

function loadBehavior() {
    try {
        if (!fs.existsSync(behaviorFile)) return null;
        const content = fs.readFileSync(behaviorFile, 'utf8');
        return JSON.parse(content);
    } catch (error) {
        console.error('Error loading behavior config:', error.message);
        return null;
    }
}

function saveBehavior(obj) {
    try {
        fs.mkdirSync(path.dirname(behaviorFile), { recursive: true });
        fs.writeFileSync(behaviorFile, JSON.stringify(obj, null, 2));
        return true;
    } catch (error) {
        console.error('Error saving behavior config:', error.message);
        return false;
    }
}

async function getAIResponse(message, contextItems = [], behavior = null, userId) {
    try {
        const contextBlock = ragEngine.buildContextBlock(contextItems);
        if (!behavior) {
            behavior = loadBehavior() || {
                system_instructions: 'Jawab berdasarkan konteks secara ramah.',
                fallback_response: 'Mohon maaf, data tidak ditemukan.',
                max_sentences: 20,
                language: 'id'
            };
        }

        const systemParts = [];

        if (behavior.system_instructions) systemParts.push(behavior.system_instructions);

        systemParts.push(`\n=== DATA KATALOG TOKO ===`);
        if (contextItems.length > 0) {
            systemParts.push(contextBlock);
            systemParts.push(`\nPanduan Kritis Saat Menjawab:
1. CEK MEREK: Kamu adalah spesialis laptop ASUS. Jika pelanggan menyebut merek SELAIN ASUS, JANGAN berikan data di atas! Langsung tolak dengan sopan, jelaskan kamu hanya menjual ASUS, dan tawarkan alternatif.
2. Jika pelanggan mencari merek ASUS atau meminta "tampilkan produk/katalog", gunakan data di atas untuk menjawab. JIKA diminta, WAJIB BERIKAN MINIMAL 10 PRODUK.
3. Jika pelanggan membandingkan harga (termurah/termahal/terbaik), pilih yang paling sesuai dari data di atas dan jelaskan alasannya.`);
        } else {
            systemParts.push(`[Tidak ada data produk yang relevan dengan pesan ini]`);
            systemParts.push(`\nPanduan Kritis: 
- Jika pesan pelanggan HANYA berupa sapaan, balaslah dengan SANGAT HANGAT dan CERIA.
- JIKA pelanggan menanyakan spesifikasi/merek laptop tapi datanya memang tidak ada, BARU tolak dengan halus menggunakan kalimat ini: "${behavior.fallback_response}"`);
        }

        systemParts.push(`\n=== ATURAN FORMAT BALASAN ===`);
        systemParts.push(`- Wajib gunakan baris baru (enter) antar kalimat/poin agar rapi dibaca di WhatsApp.`);
        systemParts.push(`- Bahasa: ${behavior.language || 'id'}.`);

        const systemMessage = systemParts.join('\n');

        let history = chatHistories.get(userId) || [];

        const messages = [
            { role: 'system', content: systemMessage },
            ...history,
            { role: 'user', content: message }
        ];

        const completion = await groq.chat.completions.create({
            messages: messages,
            model: process.env.GROQ_MODEL || 'llama-3.1-8b-instant',
            max_tokens: Number(process.env.GROQ_MAX_TOKENS || 1024),
            temperature: 0.3
        });

        const aiResponseText = completion.choices[0].message.content;

        history.push({ role: 'user', content: message });
        history.push({ role: 'assistant', content: aiResponseText });

        if (history.length > 8) {
            history = history.slice(history.length - 8);
        }

        chatHistories.set(userId, history);

        return aiResponseText;
    } catch (error) {
        console.error('Error getting AI response:', error.message);
        return null;
    }
}

async function startBot() {
    if (isReady || isInitializing) {
        return { success: false, message: 'Bot sudah berjalan atau sedang dimulai' };
    }
    if (isCleaning) {
        return { success: false, message: 'Bot sedang dihentikan, harap tunggu' };
    }

    isInitializing = true;

    try {
        const clientInstance = initializeClient();
        await clientInstance.initialize();
        isInitializing = false;
        return { success: true, message: 'Bot dimulai, silakan scan QR code' };
    } catch (error) {
        isInitializing = false;
        client = null;
        qrCodeData = null;
        isCleaning = false;
        throw error;
    }
}

function initializeClient() {
    if (client) return client;

    client = new Client({
        authStrategy: new LocalAuth({ clientId: 'whatsapp-bot' }),
        puppeteer: {
            headless: true,
            args: [
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-dev-shm-usage',
                '--disable-web-resources',
                '--disable-sync',
                '--disable-translate',
                '--disable-extensions',
                '--disable-default-apps',
                '--disable-component-extensions-with-background-pages'
            ],
            timeout: 120000
        }
    });

    client.on('qr', (qr) => {
        console.log('\n📱 QR Code Generated');
        console.log('\n🔗 Scan QR Code di bawah untuk connect bot:\n');
        qrCodeData = qr;
        qrcode.generate(qr, { small: true });
        console.log('\n');
    });

    client.on('ready', () => {
        console.log('✅ Bot is ready!');
        isReady = true;
        isCleaning = false;
    });

    client.on('authenticated', () => {
        console.log('✅ Client authenticated');
    });

    client.on('disconnected', (reason) => {
        console.log('❌ Client disconnected:', reason);
        isReady = false;
        client = null;
    });

    const handleIncomingMessage = async (msg, eventName) => {
        try {
            const messageId = msg && msg.id && msg.id._serialized ? msg.id._serialized : null;
            if (messageId) {
                if (handledMessageIds.has(messageId)) {
                    return;
                }
                handledMessageIds.add(messageId);
                setTimeout(() => handledMessageIds.delete(messageId), 5 * 60 * 1000);
            }

            if (msg.fromMe) return;

            const isPersonalChat = msg.from.endsWith('@c.us') || msg.from.endsWith('@lid');
            const isNotStatus = !msg.from.endsWith('@status');

            if (!isPersonalChat || !isNotStatus) return;

            console.log(`📩 Pesan dari ${msg.from}: ${msg.body}`);

            try {
                await msg.getChat().then(chat => chat.sendStateTyping());
            } catch (e) { }

            const knowledge = loadKnowledge();
            const keyword = msg.body.toLowerCase().trim();

            if (knowledge.responses && knowledge.responses[keyword]) {
                await msg.reply(knowledge.responses[keyword]);
                console.log('↪️ Dibalas via FAQ (Keyword Match)');
            } else {
                const allDocuments = datasetManager.getAllDocuments();

                // NAIKKAN TOP K MENJADI 15 AGAR BOT PUNYA CUKUP DATA UNTUK MENAMPILKAN 10 PRODUK
                const contextItems = ragEngine.retrieveContext(
                    msg.body,
                    allDocuments,
                    Number(process.env.RAG_TOP_K || 15)
                );

                console.log(`🔍 AI Menarik ${contextItems.length} konteks yang relevan`);

                const timeoutPromise = new Promise((_, reject) =>
                    setTimeout(() => reject(new Error('AI response timeout')), 15000)
                );

                try {
                    const behavior = loadBehavior();

                    const aiResponse = await Promise.race([
                        getAIResponse(msg.body, contextItems, behavior, msg.from),
                        timeoutPromise
                    ]);

                    if (aiResponse) {
                        await msg.reply(aiResponse);
                        console.log(`✅ Berhasil dibalas oleh AI`);
                    } else {
                        await msg.reply('Maaf Kak, sistem kami sedang sibuk. Silakan coba beberapa saat lagi ya 🙏');
                    }
                } catch (aiError) {
                    console.error('AI Error:', aiError.message);
                    await msg.reply('Maaf Kak, sistem kami sedang ada kendala. Silakan coba beberapa saat lagi 🙏');
                }
            }
        } catch (error) {
            console.error('Message handler error:', error.message);
        }
    };

    client.on('message', (msg) => handleIncomingMessage(msg, 'message'));

    return client;
}

app.get('/api/bot/status', (req, res) => {
    res.json({
        isReady,
        isCleaning,
        isInitializing,
        hasQRCode: qrCodeData ? true : false
    });
});

app.post('/api/bot/start', async (req, res) => {
    try {
        const result = await startBot();
        return res.json(result);
    } catch (error) {
        res.status(500).json({
            message: 'Error memulai bot. Pastikan koneksi internet stabil dan coba lagi.',
            success: false
        });
    }
});

app.post('/api/bot/stop', async (req, res) => {
    try {
        if (!client) {
            return res.json({ message: 'Bot tidak sedang berjalan', success: false });
        }
        isCleaning = true;
        isReady = false;
        qrCodeData = null;
        const clientToDestroy = client;
        client = null;
        res.json({ message: 'Bot sudah dihentikan', success: true });

        setImmediate(async () => {
            try {
                await clientToDestroy.destroy();
            } catch (destroyError) {
                console.error('Error destroying client:', destroyError.message);
            } finally {
                isCleaning = false;
            }
        });
    } catch (error) {
        isCleaning = false;
        res.status(500).json({ message: 'Error menghentikan bot: ' + error.message, success: false });
    }
});

app.get('/api/bot/qr', (req, res) => {
    if (qrCodeData) {
        res.json({ qr: qrCodeData });
    } else {
        res.json({ qr: null });
    }
});

app.get('/api/datasets', (req, res) => {
    res.json({
        datasets: datasetManager.listDatasets(),
        totalDocuments: datasetManager.getAllDocuments().length
    });
});

app.get('/api/datasets/:name', (req, res) => {
    const docs = datasetManager.getDatasetDocuments(req.params.name);
    if (docs.length === 0) {
        return res.status(404).json({ message: 'Dataset tidak ditemukan' });
    }
    res.json({ documents: docs });
});

app.post('/api/datasets', (req, res) => {
    try {
        const { name, data } = req.body;
        if (!name || !data) {
            return res.status(400).json({ message: 'name dan data harus diisi' });
        }
        const result = datasetManager.saveDataset(name, data);
        res.json(result);
    } catch (error) {
        res.status(500).json({ message: 'Error: ' + error.message });
    }
});

app.get('/api/knowledge/keywords', (req, res) => {
    const knowledge = loadKnowledge();
    res.json(knowledge);
});

app.post('/api/knowledge/keyword', (req, res) => {
    try {
        const { keyword, response } = req.body;
        if (!keyword || !response) {
            return res.status(400).json({ message: 'Keyword dan response harus diisi', success: false });
        }
        const knowledge = loadKnowledge();
        knowledge.responses[keyword.toLowerCase().trim()] = response;
        if (saveKnowledge(knowledge)) {
            res.json({ message: 'Keyword berhasil disimpan', success: true });
        } else {
            res.status(500).json({ message: 'Error menyimpan keyword', success: false });
        }
    } catch (error) {
        res.status(500).json({ message: 'Error: ' + error.message, success: false });
    }
});

app.delete('/api/knowledge/keyword/:keyword', (req, res) => {
    try {
        const keyword = decodeURIComponent(req.params.keyword).toLowerCase();
        const knowledge = loadKnowledge();
        if (knowledge.responses[keyword]) {
            delete knowledge.responses[keyword];
            if (saveKnowledge(knowledge)) {
                res.json({ message: 'Keyword berhasil dihapus', success: true });
            } else {
                res.status(500).json({ message: 'Error menghapus keyword', success: false });
            }
        } else {
            res.status(404).json({ message: 'Keyword tidak ditemukan', success: false });
        }
    } catch (error) {
        res.status(500).json({ message: 'Error: ' + error.message, success: false });
    }
});

app.get('/api/behavior', (req, res) => {
    try {
        const behavior = loadBehavior();
        if (!behavior) return res.status(404).json({ message: 'Behavior config not found' });
        res.json(behavior);
    } catch (error) {
        res.status(500).json({ message: 'Error: ' + error.message });
    }
});

app.post('/api/behavior', (req, res) => {
    try {
        const obj = req.body;
        if (!obj || typeof obj !== 'object') {
            return res.status(400).json({ message: 'Invalid behavior object' });
        }
        const saved = saveBehavior(obj);
        if (saved) return res.json({ message: 'Behavior saved', success: true });
        res.status(500).json({ message: 'Error saving behavior', success: false });
    } catch (error) {
        res.status(500).json({ message: 'Error: ' + error.message });
    }
});

app.listen(PORT, () => {
    console.log(`Server berjalan di http://localhost:${PORT}`);
    console.log(`Admin Dashboard: http://localhost:${PORT}`);
    console.log(`Datasets loaded: ${datasetManager.listDatasets().length}`);

    if (process.env.AUTO_START_BOT !== 'false') {
        setTimeout(() => {
            startBot().catch(error => {
                console.error('Error auto-starting bot:', error.message);
            });
        }, 500);
    }
});