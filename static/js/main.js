/**
 * main.js — VERIDEX Frontend Controller
 * Ferrari Red theme · Matrix Construct aesthetic
 */

document.addEventListener('DOMContentLoaded', function () {

  // ── Tab Switching ────────────────────────────────────────────
  const tabText    = document.getElementById('tab-text');
  const tabOcr     = document.getElementById('tab-ocr');
  const textContent = document.getElementById('text-tab-content');
  const ocrContent  = document.getElementById('ocr-tab-content');

  function activateTab(tab) {
    if (!tabText || !tabOcr) return;

    if (tab === 'text') {
      if (textContent) { textContent.style.display = 'flex'; textContent.style.flexDirection = 'column'; }
      if (ocrContent)  ocrContent.style.display = 'none';
      tabText.classList.add('active');
      tabOcr.classList.remove('active');
    } else {
      if (ocrContent)  { ocrContent.style.display = 'flex'; ocrContent.style.flexDirection = 'column'; }
      if (textContent) textContent.style.display = 'none';
      tabOcr.classList.add('active');
      tabText.classList.remove('active');
    }
  }

  if (tabText) tabText.addEventListener('click', () => activateTab('text'));
  if (tabOcr)  tabOcr.addEventListener('click',  () => activateTab('ocr'));

  // ── Character Counter ────────────────────────────────────────
  const textarea = document.getElementById('news_text');
  const counter  = document.getElementById('char-counter');
  if (textarea && counter) {
    textarea.addEventListener('input', () => {
      counter.textContent = textarea.value.length;
    });
  }

  // ── OCR File Input ───────────────────────────────────────────
  const fileInput   = document.getElementById('screenshot-input');
  const dropZone    = document.getElementById('ocr-drop-zone');
  const filePreview = document.getElementById('file-preview');
  const fileNameEl  = document.getElementById('file-name');
  const removeFile  = document.getElementById('remove-file');

  function showFilePreview() {
    const file = fileInput && fileInput.files[0];
    if (file && filePreview && fileNameEl) {
      fileNameEl.textContent = file.name;
      filePreview.classList.remove('hidden');
      filePreview.style.display = 'flex';
      if (dropZone) {
        dropZone.style.display  = 'none';
      }
    }
  }

  if (fileInput) fileInput.addEventListener('change', showFilePreview);

  if (dropZone) {
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('drag-over');
    });
    dropZone.addEventListener('dragleave', () => {
      dropZone.classList.remove('drag-over');
    });
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('drag-over');
      const file = e.dataTransfer.files[0];
      if (file && fileInput) {
        try {
          const dt = new DataTransfer();
          dt.items.add(file);
          fileInput.files = dt.files;
          showFilePreview();
        } catch(_) {}
      }
    });
  }

  if (removeFile) {
    removeFile.addEventListener('click', () => {
      if (fileInput)   fileInput.value = '';
      if (filePreview) { filePreview.classList.add('hidden'); filePreview.style.display = 'none'; }
      if (dropZone)    dropZone.style.display = '';
    });
  }

  // ── Form Submit → Show Matrix Construct Loading Overlay ──────
  const form           = document.getElementById('verify-form');
  const formCard       = document.getElementById('form-card');
  const loadingOverlay = document.getElementById('loading-overlay');
  const submitBtn      = document.getElementById('submit-btn');

  if (form && loadingOverlay) {
    form.addEventListener('submit', function (e) {
      const hasText = textarea && textarea.value.trim().length > 0;
      const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;

      if (!hasText && !hasFile) {
        e.preventDefault();
        showToast('Please enter a claim or upload a screenshot before initiating verification.');
        return;
      }

      // Fade transition to loading overlay
      if (formCard) {
        formCard.style.opacity = '0';
        formCard.style.transition = 'opacity 0.4s ease';
        setTimeout(() => {
          formCard.style.display = 'none';
          loadingOverlay.style.opacity = '0';
          loadingOverlay.style.display = 'flex';
          loadingOverlay.style.flexDirection = 'column';
          loadingOverlay.style.alignItems = 'center';
          loadingOverlay.style.justifyContent = 'center';
          loadingOverlay.style.transition = 'opacity 0.5s ease';
          setTimeout(() => loadingOverlay.style.opacity = '1', 50);
        }, 400);
      }

      if (submitBtn) submitBtn.disabled = true;

      // Start the Matrix Cipher Decoder
      startMatrixCipher();

      // Start the animated progress bar (0 → 90% over 30s)
      startProgressBar();

      // Start the pipeline step auto-activation
      startPipelineSteps();

      // Start elapsed timer
      startElapsedTimer();
    });
  }

  // ── Matrix Rapid Cipher Decoder ──────────────────────────────
  function startMatrixCipher() {
    const cipherEl = document.getElementById('matrix-cipher');
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@#$%&*+<>?=';
    if (cipherEl) {
      setInterval(() => {
        cipherEl.innerText = chars[Math.floor(Math.random() * chars.length)];
      }, 60);
    }
  }

  // ── Animated Progress Bar ────────────────────────────────────
  function startProgressBar() {
    const fill = document.getElementById('progress-fill');
    if (!fill) return;
    let progress = 0;
    const interval = setInterval(() => {
      progress += 1; // 1% every 100ms → reaches 90% in 9s
      if (progress >= 92) {
        progress = 92;
        clearInterval(interval);
      }
      fill.style.width = progress + '%';
    }, 100);
  }

  // ── Pipeline Step Auto-Activation ────────────────────────────
  function startPipelineSteps() {
    const steps = [
      { id: 'step-1', label: 'Isolating verifiable statements', delay: 0 },
      { id: 'step-2', label: 'Scanning Wikipedia & API databases', delay: 2000 },
      { id: 'step-3', label: 'Analyzing evidence against claims', delay: 4500 },
      { id: 'step-4', label: 'Aggregating agent verdicts', delay: 7000 },
    ];

    steps.forEach((step, idx) => {
      setTimeout(() => {
        const el = document.getElementById(step.id);
        if (!el) return;

        // Activate this step
        el.style.opacity = '1';
        el.classList.remove('bg-slate-50/90', 'border-slate-200');
        el.classList.add('bg-white', 'border-[#ff2800]/30', 'shadow-[0_20px_40px_-15px_rgba(255,40,0,0.12)]');

        // Activate the icon
        const icon = el.querySelector('.material-symbols-outlined');
        if (icon) {
          icon.classList.remove('text-slate-400');
          icon.classList.add('text-[#ff2800]');
        }

        // Add ping to icon container
        const iconWrap = el.querySelector('.relative.w-10');
        if (iconWrap && !iconWrap.querySelector('.step-ping')) {
          const ping = document.createElement('div');
          ping.className = 'step-ping absolute inset-0 bg-[#ff2800]/15 rounded-full animate-ping';
          iconWrap.appendChild(ping);
        }

        // Update subtitle
        const sub = el.querySelector('.step-sub');
        if (sub) {
          sub.textContent = step.label;
          sub.classList.remove('text-slate-400');
          sub.classList.add('text-[#ff2800]/90', 'animate-[pulse_1s_ease-in-out_infinite]');
        }

        // Update title color
        const title = el.querySelector('p.font-bold');
        if (title) {
          title.classList.remove('text-slate-500');
          title.classList.add('text-slate-900');
        }

        // Dim the previous step (mark as "done")
        if (idx > 0) {
          const prev = document.getElementById(steps[idx - 1].id);
          if (prev) {
            prev.style.opacity = '0.65';
            const prevPing = prev.querySelector('.step-ping');
            if (prevPing) prevPing.remove();
            const prevSub = prev.querySelector('.step-sub');
            if (prevSub) {
              prevSub.textContent = '✓ Complete';
              prevSub.classList.remove('animate-[pulse_1s_ease-in-out_infinite]');
              prevSub.classList.add('text-emerald-600');
            }
          }
        }
      }, step.delay);
    });
  }

  // ── Elapsed Timer ────────────────────────────────────────────
  function startElapsedTimer() {
    const timerEl = document.getElementById('elapsed-timer');
    if (!timerEl) return;
    let seconds = 0;
    setInterval(() => {
      seconds++;
      timerEl.textContent = seconds + 's elapsed';
    }, 1000);
  }

  // ── Matrix Easter Egg: Typing Terminal ───────────────────────
  if (textarea) {
    const originalPlaceholder = "Paste a headline, article, or political statement here...";
    const matrixMessage = "Wake up, Veridex... Follow the white rabbit...";

    textarea.setAttribute('placeholder', '');
    let i = 0;

    setTimeout(() => {
      const typeMatrix = setInterval(() => {
        textarea.setAttribute('placeholder', textarea.getAttribute('placeholder') + matrixMessage.charAt(i));
        i++;
        if (i >= matrixMessage.length) {
          clearInterval(typeMatrix);
          setTimeout(() => {
            textarea.setAttribute('placeholder', '');
            let j = 0;
            const typeReal = setInterval(() => {
              textarea.setAttribute('placeholder', textarea.getAttribute('placeholder') + originalPlaceholder.charAt(j));
              j++;
              if (j >= originalPlaceholder.length) clearInterval(typeReal);
            }, 50);
          }, 3000);
        }
      }, 100);
    }, 1500);
  }

  // ── Enter to Submit ──────────────────────────────────────────
  if (textarea && form) {
    textarea.addEventListener('keydown', function(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (submitBtn) submitBtn.click();
      }
    });
  }

  // ── Minimal toast ─────────────────────────────────────────────
  function showToast(msg) {
    const toast = document.createElement('div');
    toast.style.cssText = `
      position:fixed; bottom:24px; left:50%; transform:translateX(-50%);
      background:#1e293b; color:#fff; font-size:13px; font-weight:600;
      padding:12px 24px; border-radius:9999px; z-index:9999;
      box-shadow:0 12px 32px rgba(0,0,0,0.25);
      animation: fadeInUp 0.25s ease;
    `;
    toast.textContent = msg;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 3500);
  }

});
