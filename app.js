const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('file-info');
const uploadBtn = document.getElementById('uploadBtn');
const statusMsg = document.getElementById('statusMsg');
const resultsSection = document.getElementById('results');
const resultsColumns = document.getElementById('resultsColumns');

const GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"];
const SAMPLE_RATE = 16000;
const N_MELS = 96;
const TARGET_FRAMES = 1366;
const HOP_LENGTH = 351;

let selectedFile = null;
const ortSessions = {
    'mgc_model_jamendo.onnx': null,
    'mgc_model_gtzan.onnx': null
};
const modelCards = document.querySelectorAll('.model-card');

// Dynamic model loading function
async function updateActiveModels() {
    const activeCards = document.querySelectorAll('.model-card.active');
    uploadBtn.disabled = true;
    
    let loadingNames = [];
    for (const card of activeCards) {
        const modelPath = card.getAttribute('data-model');
        const modelName = modelPath.includes('jamendo') ? 'MTG-Jamendo' : 'GTZAN';
        
        if (!ortSessions[modelPath]) {
            loadingNames.push(modelName);
            statusMsg.textContent = `Loading ${loadingNames.join(' & ')}...`;
            try {
                const modelUrl = `./assets/${modelPath}`;
                ortSessions[modelPath] = await ort.InferenceSession.create(modelUrl);
            } catch (e) {
                statusMsg.textContent = `Failed to load ${modelName} model. Ensure it is in the assets folder.`;
                console.error(e);
                return;
            }
        }
    }

    const activeNames = Array.from(activeCards).map(c => 
        c.getAttribute('data-model').includes('jamendo') ? 'MTG-Jamendo' : 'GTZAN'
    );
    statusMsg.textContent = `${activeNames.join(' & ')} model(s) ready.`;
    if (selectedFile && activeCards.length > 0) {
        uploadBtn.disabled = false;
    }
}

// Initialize models
updateActiveModels();

// Listen for model card click events
modelCards.forEach(card => {
    card.addEventListener('click', () => {
        const modelPath = card.getAttribute('data-model');
        
        if (card.classList.contains('active')) {
            // Only allow de-selection if there is at least one other active card
            const activeCards = document.querySelectorAll('.model-card.active');
            if (activeCards.length > 1) {
                card.classList.remove('active');
            }
        } else {
            card.classList.add('active');
        }
        
        resultsSection.style.display = 'none';
        updateActiveModels();
    });
});


dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
});

dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
});

dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) handleFileSelect(e.dataTransfer.files[0]);
});

function handleFileSelect(file) {
    selectedFile = file;
    fileInfo.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    resultsSection.style.display = 'none';
    statusMsg.textContent = '';
    
    // Enable upload button if all active models are loaded
    const activeCards = document.querySelectorAll('.model-card.active');
    let allReady = true;
    activeCards.forEach(card => {
        const modelPath = card.getAttribute('data-model');
        if (!ortSessions[modelPath]) allReady = false;
    });
    if (allReady && activeCards.length > 0) {
        uploadBtn.disabled = false;
    }
}

// Convert Hertz to Mel scale (HTK formula)
function hzToMel(hz) {
    return 2595 * Math.log10(1 + hz / 700);
}

// Convert Mel scale back to Hertz
function melToHz(mel) {
    return 700 * (Math.pow(10, mel / 2595) - 1);
}

// Compute triangular Mel-filterbank weights matching Librosa's 'slaney' normalization
function getMelFilterbank(sr, nFft, nMels) {
    const minHz = 0.0;
    const maxHz = sr / 2;
    const minMel = hzToMel(minHz);
    const maxMel = hzToMel(maxHz);

    const mels = new Float32Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) {
        mels[i] = minMel + (i * (maxMel - minMel)) / (nMels + 1);
    }

    const freqs = new Float32Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) {
        freqs[i] = melToHz(mels[i]);
    }

    const fftBins = new Int32Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) {
        fftBins[i] = Math.floor((nFft + 1) * freqs[i] / sr);
    }

    const filterbank = [];
    const numFftBins = nFft / 2 + 1;

    for (let m = 0; m < nMels; m++) {
        const row = new Float32Array(numFftBins);
        const startBin = fftBins[m];
        const centerBin = fftBins[m + 1];
        const endBin = fftBins[m + 2];

        // Left slope of triangle
        for (let k = startBin; k < centerBin; k++) {
            row[k] = (k - startBin) / (centerBin - startBin);
        }
        // Right slope of triangle
        for (let k = centerBin; k <= endBin; k++) {
            if (k < numFftBins) {
                row[k] = (endBin - k) / (endBin - centerBin);
            }
        }

        // Apply Slaney area normalization
        const enorm = 2.0 / (freqs[m + 2] - freqs[m]);
        for (let k = 0; k < numFftBins; k++) {
            row[k] *= enorm;
        }

        filterbank.push(row);
    }

    return filterbank;
}

// Helper to calculate bit reversal index for Cooley-Tukey FFT
function bitReverse(n, bits) {
    let reversed = 0;
    for (let i = 0; i < bits; i++) {
        if ((n & (1 << i)) !== 0) {
            reversed |= (1 << (bits - 1 - i));
        }
    }
    return reversed;
}

// High performance iterative Cooley-Tukey Fast Fourier Transform (FFT)
function computeFFT(re, im) {
    const n = re.length;
    const bits = Math.round(Math.log2(n));

    for (let i = 0; i < n; i++) {
        const j = bitReverse(i, bits);
        if (i < j) {
            let temp = re[i];
            re[i] = re[j];
            re[j] = temp;

            temp = im[i];
            im[i] = im[j];
            im[j] = temp;
        }
    }

    for (let len = 2; len <= n; len <<= 1) {
        const angle = -2 * Math.PI / len;
        const wlenRe = Math.cos(angle);
        const wlenIm = Math.sin(angle);

        for (let i = 0; i < n; i += len) {
            let wRe = 1.0;
            let wIm = 0.0;
            const half = len >> 1;

            for (let j = 0; j < half; j++) {
                const uRe = re[i + j];
                const uIm = im[i + j];
                const tRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
                const tIm = re[i + j + half] * wIm + im[i + j + half] * wRe;

                re[i + j] = uRe + tRe;
                im[i + j] = uIm + tIm;
                re[i + j + half] = uRe - tRe;
                im[i + j + half] = uIm - tIm;

                const nextWRe = wRe * wlenRe - wIm * wlenIm;
                const nextWIm = wRe * wlenIm + wIm * wlenRe;
                wRe = nextWRe;
                wIm = nextWIm;
            }
        }
    }
}

// Generate periodic Hann window coefficients matching Librosa
function getHannWindow(size) {
    const win = new Float32Array(size);
    for (let i = 0; i < size; i++) {
        win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / size));
    }
    return win;
}

// Complete Mel-spectrogram feature extractor matching Python Librosa output
async function extractMelSpectrogram(audioBuffer) {
    const signal = audioBuffer.getChannelData(0); // Use mono channel
    const nFft = 2048;
    const hopLength = HOP_LENGTH;
    const numFrames = TARGET_FRAMES;
    const nMels = N_MELS;
    const sr = SAMPLE_RATE;

    const fftSize = nFft;
    const numFftBins = fftSize / 2 + 1;

    // Precompute parameters
    const window = getHannWindow(fftSize);
    const filterbank = getMelFilterbank(sr, fftSize, nMels);

    // Pad signal with nFft // 2 zeros on both sides (center=True in Librosa)
    const padLen = Math.floor(nFft / 2);
    const paddedSignal = new Float32Array(signal.length + 2 * padLen);
    paddedSignal.set(signal, padLen);

    const spectrogram = new Float32Array(nMels * numFrames);

    // Temp buffers
    const re = new Float32Array(fftSize);
    const im = new Float32Array(fftSize);
    const power = new Float32Array(numFftBins);

    for (let t = 0; t < numFrames; t++) {
        const startSample = t * hopLength;

        // 1. Extract and window frame
        for (let i = 0; i < fftSize; i++) {
            const idx = startSample + i;
            if (idx < paddedSignal.length) {
                re[i] = paddedSignal[idx] * window[i];
            } else {
                re[i] = 0.0;
            }
            im[i] = 0.0;
        }

        // 2. Compute FFT
        computeFFT(re, im);

        // 3. Compute Power Spectrum
        for (let k = 0; k < numFftBins; k++) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        // 4. Map to Mel filterbank and convert to decibels
        for (let mel = 0; mel < nMels; mel++) {
            const filter = filterbank[mel];
            let melEnergy = 0.0;
            for (let k = 0; k < numFftBins; k++) {
                melEnergy += power[k] * filter[k];
            }
            
            // Convert to dB (log scale matching human perception thresholds)
            const val = 10.0 * Math.log10(Math.max(1e-10, melEnergy));
            
            // Store in flat array with shape [nMels, numFrames]
            spectrogram[mel * numFrames + t] = val;
        }
    }

    // Apply top_db thresholding (80 dB dynamic range matching Librosa default)
    let maxVal = -Infinity;
    for (let i = 0; i < spectrogram.length; i++) {
        if (spectrogram[i] > maxVal) {
            maxVal = spectrogram[i];
        }
    }
    const topDb = 80.0;
    const threshold = maxVal - topDb;
    for (let i = 0; i < spectrogram.length; i++) {
        if (spectrogram[i] < threshold) {
            spectrogram[i] = threshold;
        }
    }

    return spectrogram;
}


uploadBtn.addEventListener('click', async () => {
    const activeCards = document.querySelectorAll('.model-card.active');
    if (!selectedFile || activeCards.length === 0) return;

    uploadBtn.disabled = true;
    statusMsg.textContent = 'Decoding audio file...';
    resultsSection.style.display = 'none';

    try {
        // Decode audio using Web Audio API (force resampling to 16kHz via OfflineAudioContext)
        const tempCtx = new (window.AudioContext || window.webkitAudioContext)();
        const arrayBuffer = await selectedFile.arrayBuffer();
        const originalBuffer = await tempCtx.decodeAudioData(arrayBuffer);
        
        statusMsg.textContent = 'Resampling audio to 16kHz...';
        const offlineCtx = new OfflineAudioContext(
            1, // Mono channel
            Math.floor(originalBuffer.duration * SAMPLE_RATE),
            SAMPLE_RATE
        );
        
        const bufferSource = offlineCtx.createBufferSource();
        bufferSource.buffer = originalBuffer;
        bufferSource.connect(offlineCtx.destination);
        bufferSource.start();
        
        const audioBuffer = await offlineCtx.startRendering();
        await tempCtx.close();


        statusMsg.textContent = 'Extracting Mel-spectrogram features...';
        const spectrogramData = await extractMelSpectrogram(audioBuffer);

        statusMsg.textContent = 'Running model inference...';
        const resultsData = {};

        for (const card of activeCards) {
            const modelPath = card.getAttribute('data-model');
            const modelKey = modelPath.includes('jamendo') ? 'jamendo' : 'gtzan';
            const session = ortSessions[modelPath];

            if (session) {
                // Use a slice of the buffer to ensure independent execution states
                const inputTensor = new ort.Tensor('float32', spectrogramData.slice(), [1, 1, N_MELS, TARGET_FRAMES]);
                
                const feeds = { input: inputTensor };
                const results = await session.run(feeds);
                const output = results.output.data;

                // Apply Softmax activation manually on output logs
                const exps = Array.from(output).map(Math.exp);
                const sumExps = exps.reduce((a, b) => a + b, 0);
                const probabilities = exps.map(x => x / sumExps);

                resultsData[modelKey] = GENRES.map((genre, idx) => ({
                    genre: genre,
                    probability: probabilities[idx]
                })).sort((a, b) => b.probability - a.probability);
            }
        }

        displayResults(resultsData);
        statusMsg.textContent = '';
    } catch (error) {
        statusMsg.textContent = `Error: ${error.message}`;
        console.error(error);
    } finally {
        uploadBtn.disabled = false;
    }
});

function displayResults(resultsData) {
    resultsColumns.innerHTML = '';
    resultsSection.style.display = 'block';

    const keys = Object.keys(resultsData);
    keys.forEach(key => {
        const title = key === 'jamendo' ? 'MTG-Jamendo Model Predictions' : 'GTZAN Model Predictions';
        const predictions = resultsData[key];

        const col = document.createElement('div');
        col.className = 'results-column';
        
        const h3 = document.createElement('h3');
        h3.textContent = title;
        col.appendChild(h3);

        const list = document.createElement('div');
        list.className = 'predictions-list';

        predictions.forEach(pred => {
            const percentage = (pred.probability * 100).toFixed(1);
            const row = document.createElement('div');
            row.className = 'genre-row';
            row.innerHTML = `
                <div class="genre-name">${pred.genre}</div>
                <div class="progress-bar-container">
                    <div class="progress-bar" style="width: ${percentage}%"></div>
                </div>
                <div class="genre-percentage">${percentage}%</div>
            `;
            list.appendChild(row);
        });

        col.appendChild(list);
        resultsColumns.appendChild(col);
    });
}
