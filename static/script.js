(function () {
  const form = document.getElementById('predictor-form');
  const predictBtn = document.getElementById('predict-btn');
  const predictBtnText = document.getElementById('predict-btn-text');
  const resetBtn = document.getElementById('reset-btn');
  const errorBox = document.getElementById('error-message');
  const resultCard = document.getElementById('result-card');
  const resultScore = document.getElementById('result-score');
  const resultLevel = document.getElementById('result-level');
  const progressTrack = document.getElementById('progress-track');
  const progressFill = document.getElementById('progress-fill');
  const suggestionsList = document.getElementById('suggestions-list');

  const FIELD_RULES = [
    { id: 'sleep-hours', key: 'sleep_hours', label: 'Sleep Hours', min: 0, max: 16 },
    { id: 'study-hours', key: 'study_hours', label: 'Study Hours', min: 0, max: 16 },
    { id: 'mobile-hours', key: 'mobile_usage', label: 'Mobile Usage Hours', min: 0, max: 16 },
    { id: 'exercise-minutes', key: 'exercise_minutes', label: 'Exercise Minutes', min: 0, max: 180 },
    { id: 'stress-level', key: 'stress_level', label: 'Stress Level', min: 1, max: 10 },
    { id: 'motivation-level', key: 'motivation_level', label: 'Motivation Level', min: 1, max: 10 }
  ];

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
    errorBox.classList.remove('hidden');
  }

  function clearError() {
    errorBox.textContent = '';
    errorBox.hidden = true;
    errorBox.classList.add('hidden');
  }

  function setLoading(isLoading) {
    predictBtn.disabled = isLoading;
    resetBtn.disabled = isLoading;
    predictBtnText.textContent = isLoading ? 'Predicting...' : 'Predict Productivity';
    predictBtn.classList.toggle('opacity-70', isLoading);
    predictBtn.classList.toggle('cursor-wait', isLoading);
  }

  function clearResult() {
    resultScore.textContent = '';
    resultLevel.textContent = '';
    progressTrack.setAttribute('aria-valuenow', '0');
    progressFill.style.width = '0%';
    suggestionsList.innerHTML = '';
    resultCard.hidden = true;
    resultCard.classList.add('hidden');
  }

  function readAndValidateInputs() {
    const payload = {};

    for (const rule of FIELD_RULES) {
      const inputEl = document.getElementById(rule.id);
      const rawValue = inputEl.value.trim();

      if (rawValue === '') {
        inputEl.focus();
        return { error: `Please enter ${rule.label} (${rule.min} to ${rule.max}).` };
      }

      const numValue = Number(rawValue);
      if (!Number.isFinite(numValue) || numValue < rule.min || numValue > rule.max) {
        inputEl.focus();
        return { error: `${rule.label} must be between ${rule.min} and ${rule.max}.` };
      }

      payload[rule.key] = numValue;
    }

    return { payload };
  }

  function renderPrediction(data) {
    const score = Number(data.score);
    resultScore.textContent = `${score}/100`;
    resultLevel.textContent = data.category;
    progressTrack.setAttribute('aria-valuenow', String(score));
    progressFill.style.width = `${score}%`;

    suggestionsList.innerHTML = '';
    (data.suggestions || []).forEach(function (text) {
      const li = document.createElement('li');
      li.setAttribute('data-design-text-token', 'body-md');
      li.textContent = text;
      suggestionsList.appendChild(li);
    });

    resultCard.hidden = false;
    resultCard.classList.remove('hidden');
  }

  form.addEventListener('submit', async function (event) {
    event.preventDefault();
    clearError();

    const validation = readAndValidateInputs();
    if (validation.error) {
      showError(validation.error);
      return;
    }

    setLoading(true);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(validation.payload)
      });

      const data = await response.json();

      if (!response.ok) {
        showError(data.error || 'Unable to generate prediction. Please check your inputs.');
        return;
      }

      renderPrediction(data);
    } catch (err) {
      showError('Could not connect to the prediction server. Please try again.');
    } finally {
      setLoading(false);
    }
  });

  resetBtn.addEventListener('click', function () {
    form.reset();
    clearError();
    clearResult();
  });
})();
