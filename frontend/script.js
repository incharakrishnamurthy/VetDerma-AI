// ============================================================
// VETDERMA AI - FRONTEND JAVASCRIPT
// ============================================================

const API_BASE_URL = "";


// ============================================================
// GLOBAL STATE
// ============================================================

let selectedAnimal = "";
let selectedImage = null;
let currentUser = null;


// ============================================================
// DOM HELPERS
// ============================================================

function getElement(...ids) {
    for (const id of ids) {
        const element = document.getElementById(id);

        if (element) {
            return element;
        }
    }

    return null;
}


// ============================================================
// INITIALIZATION
// ============================================================

document.addEventListener("DOMContentLoaded", function () {

    console.log("VetDerma AI frontend loaded.");

    loadSavedUser();

    setupImagePreview();

    setupAnimalSelection();

    setupPrediction();

    setupLogin();

    setupRegister();

    setupLogout();

    setupHistory();

});


// ============================================================
// LOAD SAVED USER
// ============================================================

function loadSavedUser() {

    const savedUser = localStorage.getItem(
        "vetderma_user"
    );

    if (!savedUser) {
        return;
    }

    try {

        currentUser = JSON.parse(savedUser);

        console.log(
            "Saved user loaded:",
            currentUser
        );

    } catch (error) {

        console.error(
            "Could not load saved user:",
            error
        );

        localStorage.removeItem(
            "vetderma_user"
        );
    }
}


// ============================================================
// IMAGE PREVIEW
// ============================================================

function setupImagePreview() {

    const imageInput = getElement(
        "imageInput",
        "image-input",
        "fileInput",
        "image"
    );

    if (!imageInput) {
        console.log("Image input not found.");
        return;
    }

    imageInput.addEventListener(
        "change",
        function () {

            const file = this.files[0];

            if (!file) {
                return;
            }

            selectedImage = file;

            showImagePreview(file);
        }
    );
}


// ============================================================
// SHOW IMAGE PREVIEW
// ============================================================

function showImagePreview(file) {

    const preview = getElement(
        "imagePreview",
        "image-preview",
        "previewImage",
        "preview"
    );

    if (!preview) {
        return;
    }

    const imageURL = URL.createObjectURL(
        file
    );

    if (preview.tagName === "IMG") {

        preview.src = imageURL;

        preview.style.display = "block";

    } else {

        preview.style.backgroundImage =
            `url("${imageURL}")`;

        preview.style.backgroundSize =
            "cover";

        preview.style.backgroundPosition =
            "center";

        preview.style.display =
            "block";
    }
}


// ============================================================
// ANIMAL SELECTION
// ============================================================

function setupAnimalSelection() {

    const animalButtons = document.querySelectorAll(
        "[data-animal]"
    );

    animalButtons.forEach(
        function (button) {

            button.addEventListener(
                "click",
                function () {

                    const animal =
                        this.dataset.animal;

                    selectAnimal(
                        animal
                    );
                }
            );
        }
    );


    const dogButton = getElement(
        "dogButton",
        "dog-btn",
        "dog"
    );

    const cowButton = getElement(
        "cowButton",
        "cow-btn",
        "cow"
    );


    if (dogButton) {

        dogButton.addEventListener(
            "click",
            function () {

                selectAnimal("dog");
            }
        );
    }


    if (cowButton) {

        cowButton.addEventListener(
            "click",
            function () {

                selectAnimal("cow");
            }
        );
    }
}


// ============================================================
// SELECT ANIMAL
// ============================================================

function selectAnimal(animal) {

    animal =
        String(animal)
        .toLowerCase()
        .trim();


    if (
        animal !== "dog" &&
        animal !== "cow"
    ) {
        return;
    }


    selectedAnimal = animal;


    console.log(
        "Selected animal:",
        selectedAnimal
    );


    const animalInput = getElement(
        "animal",
        "animalType",
        "animal-type"
    );


    if (animalInput) {

        if (
            animalInput.tagName === "SELECT"
        ) {

            animalInput.value =
                selectedAnimal;

        } else {

            animalInput.value =
                selectedAnimal;
        }
    }


    // Update active buttons

    document.querySelectorAll(
        "[data-animal]"
    ).forEach(
        function (button) {

            button.classList.toggle(
                "active",
                button.dataset.animal ===
                selectedAnimal
            );
        }
    );


    const dogButton = getElement(
        "dogButton",
        "dog-btn"
    );

    const cowButton = getElement(
        "cowButton",
        "cow-btn"
    );


    if (dogButton) {

        dogButton.classList.toggle(
            "active",
            selectedAnimal === "dog"
        );
    }


    if (cowButton) {

        cowButton.classList.toggle(
            "active",
            selectedAnimal === "cow"
        );
    }
}


// ============================================================
// PREDICTION SETUP
// ============================================================

function setupPrediction() {

    const form = getElement(
        "predictionForm",
        "prediction-form"
    );

    const button = getElement(
        "predictButton",
        "predict-btn",
        "predictBtn"
    );


    if (form) {

        form.addEventListener(
            "submit",
            function (event) {

                event.preventDefault();

                runPrediction();
            }
        );

    } else if (button) {

        button.addEventListener(
            "click",
            function (event) {

                event.preventDefault();

                runPrediction();
            }
        );
    }
}


// ============================================================
// RUN PREDICTION
// ============================================================

async function runPrediction() {

    const imageInput = getElement(
        "imageInput",
        "image-input",
        "fileInput",
        "image"
    );


    if (!selectedAnimal) {

        showMessage(
            "Please select Dog or Cow first.",
            "error"
        );

        return;
    }


    if (
        !imageInput ||
        !imageInput.files ||
        !imageInput.files.length
    ) {

        showMessage(
            "Please select an animal image.",
            "error"
        );

        return;
    }


    selectedImage =
        imageInput.files[0];


    const predictButton = getElement(
        "predictButton",
        "predict-btn",
        "predictBtn"
    );


    if (predictButton) {

        predictButton.disabled = true;

        predictButton.dataset.originalText =
            predictButton.innerText;

        predictButton.innerText =
            "Analyzing...";
    }


    // IMPORTANT:
    // Do not clear the existing result here.
    // This prevents the result section from disappearing
    // unnecessarily during page interaction.


    const formData =
        new FormData();

    formData.append(
        "image",
        selectedImage
    );

    formData.append(
        "animal",
        selectedAnimal
    );


    if (currentUser && currentUser.email) {

        formData.append(
            "user_email",
            currentUser.email
        );
    }


    try {

        const response =
            await fetch(
                `${API_BASE_URL}/predict`,
                {
                    method: "POST",
                    body: formData
                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                data.error ||
                "Prediction failed."
            );
        }


        console.log(
            "Prediction:",
            data
        );


        displayPrediction(
            data
        );


        // Refresh history after successful prediction

        loadPredictionHistory();


    } catch (error) {

        console.error(
            "Prediction error:",
            error
        );


        showMessage(
            error.message ||
            "Unable to connect to backend.",
            "error"
        );


    } finally {

        if (predictButton) {

            predictButton.disabled =
                false;

            predictButton.innerText =
                predictButton.dataset.originalText ||
                "Predict";
        }
    }
}


// ============================================================
// DISPLAY PREDICTION
// ============================================================

function displayPrediction(data) {

    const resultSection = getElement(
        "resultSection",
        "result-section",
        "predictionResult",
        "prediction-result",
        "result"
    );


    const diseaseElement = getElement(
        "diseaseResult",
        "disease-result",
        "diseaseName",
        "disease"
    );


    const confidenceElement = getElement(
        "confidenceResult",
        "confidence-result",
        "confidence"
    );


    const animalElement = getElement(
        "animalResult",
        "animal-result",
        "resultAnimal"
    );


    const predictionIdElement = getElement(
        "predictionId",
        "prediction-id"
    );


    if (diseaseElement) {

        diseaseElement.innerText =
            formatDiseaseName(
                data.disease
            );
    }


    if (confidenceElement) {

        confidenceElement.innerText =
            `${data.confidence}%`;
    }


    if (animalElement) {

        animalElement.innerText =
            capitalize(
                data.animal
            );
    }


    if (predictionIdElement) {

        predictionIdElement.innerText =
            data.prediction_id || "";
    }


    if (resultSection) {

        resultSection.style.display =
            "block";

        resultSection.hidden =
            false;

        resultSection.classList.add(
            "show"
        );


        // Scroll only ONCE after prediction.
        // We deliberately do not attach any scroll
        // listener that hides the result.

        setTimeout(
            function () {

                resultSection.scrollIntoView({
                    behavior: "smooth",
                    block: "nearest"
                });

            },
            100
        );
    }


    // Store the latest result so that other
    // frontend operations don't accidentally erase it.

    sessionStorage.setItem(
        "vetderma_last_prediction",
        JSON.stringify(data)
    );
}


// ============================================================
// RESTORE LAST RESULT
// ============================================================

function restoreLastPrediction() {

    const saved =
        sessionStorage.getItem(
            "vetderma_last_prediction"
        );


    if (!saved) {
        return;
    }


    try {

        const data =
            JSON.parse(saved);

        displayPredictionWithoutScroll(
            data
        );

    } catch (error) {

        console.error(
            "Could not restore prediction:",
            error
        );
    }
}


// ============================================================
// DISPLAY RESULT WITHOUT SCROLLING
// ============================================================

function displayPredictionWithoutScroll(
    data
) {

    const resultSection = getElement(
        "resultSection",
        "result-section",
        "predictionResult",
        "prediction-result",
        "result"
    );


    const diseaseElement = getElement(
        "diseaseResult",
        "disease-result",
        "diseaseName",
        "disease"
    );


    const confidenceElement = getElement(
        "confidenceResult",
        "confidence-result",
        "confidence"
    );


    const animalElement = getElement(
        "animalResult",
        "animal-result",
        "resultAnimal"
    );


    if (diseaseElement) {

        diseaseElement.innerText =
            formatDiseaseName(
                data.disease
            );
    }


    if (confidenceElement) {

        confidenceElement.innerText =
            `${data.confidence}%`;
    }


    if (animalElement) {

        animalElement.innerText =
            capitalize(
                data.animal
            );
    }


    if (resultSection) {

        resultSection.style.display =
            "block";

        resultSection.hidden =
            false;

        resultSection.classList.add(
            "show"
        );
    }
}


// ============================================================
// LOGIN
// ============================================================

function setupLogin() {

    const form = getElement(
        "loginForm",
        "login-form"
    );


    if (!form) {
        return;
    }


    form.addEventListener(
        "submit",
        async function (event) {

            event.preventDefault();

            await loginUser(
                form
            );
        }
    );
}


// ============================================================
// LOGIN USER
// ============================================================

async function loginUser(form) {

    const emailInput =
        form.querySelector(
            '[name="email"]'
        );

    const passwordInput =
        form.querySelector(
            '[name="password"]'
        );


    if (
        !emailInput ||
        !passwordInput
    ) {
        return;
    }


    const email =
        emailInput.value
        .trim()
        .toLowerCase();


    const password =
        passwordInput.value;


    try {

        const response =
            await fetch(
                `${API_BASE_URL}/login`,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({
                        email,
                        password
                    })
                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                data.error ||
                "Login failed."
            );
        }


        currentUser =
            data.user;


        localStorage.setItem(
            "vetderma_user",
            JSON.stringify(
                currentUser
            )
        );


        showMessage(
            "Login successful.",
            "success"
        );


        updateUserDisplay();


    } catch (error) {

        console.error(
            "Login error:",
            error
        );


        showMessage(
            error.message,
            "error"
        );
    }
}


// ============================================================
// REGISTER
// ============================================================

function setupRegister() {

    const form = getElement(
        "registerForm",
        "register-form"
    );


    if (!form) {
        return;
    }


    form.addEventListener(
        "submit",
        async function (event) {

            event.preventDefault();

            await registerUser(
                form
            );
        }
    );
}


// ============================================================
// REGISTER USER
// ============================================================

async function registerUser(form) {

    const nameInput =
        form.querySelector(
            '[name="name"]'
        );

    const roleInput =
        form.querySelector(
            '[name="role"]'
        );

    const emailInput =
        form.querySelector(
            '[name="email"]'
        );

    const passwordInput =
        form.querySelector(
            '[name="password"]'
        );


    if (
        !nameInput ||
        !roleInput ||
        !emailInput ||
        !passwordInput
    ) {
        return;
    }


    try {

        const response =
            await fetch(
                `${API_BASE_URL}/register`,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({

                        name:
                            nameInput.value.trim(),

                        role:
                            roleInput.value.trim(),

                        email:
                            emailInput.value
                            .trim()
                            .toLowerCase(),

                        password:
                            passwordInput.value
                    })
                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                data.error ||
                "Registration failed."
            );
        }


        showMessage(
            "Registration successful. You can now login.",
            "success"
        );


        form.reset();


    } catch (error) {

        console.error(
            "Registration error:",
            error
        );


        showMessage(
            error.message,
            "error"
        );
    }
}


// ============================================================
// LOGOUT
// ============================================================

function setupLogout() {

    const logoutButton = getElement(
        "logoutButton",
        "logout-btn",
        "logoutBtn"
    );


    if (!logoutButton) {
        return;
    }


    logoutButton.addEventListener(
        "click",
        function () {

            logoutUser();
        }
    );
}


// ============================================================
// LOGOUT USER
// ============================================================

function logoutUser() {

    currentUser = null;


    localStorage.removeItem(
        "vetderma_user"
    );


    showMessage(
        "Logged out successfully.",
        "success"
    );


    updateUserDisplay();
}


// ============================================================
// USER DISPLAY
// ============================================================

function updateUserDisplay() {

    const nameElement = getElement(
        "currentUserName",
        "current-user-name",
        "userName"
    );


    const emailElement = getElement(
        "currentUserEmail",
        "current-user-email",
        "userEmail"
    );


    if (currentUser) {

        if (nameElement) {

            nameElement.innerText =
                currentUser.name || "";
        }


        if (emailElement) {

            emailElement.innerText =
                currentUser.email || "";
        }

    } else {

        if (nameElement) {

            nameElement.innerText = "";
        }


        if (emailElement) {

            emailElement.innerText = "";
        }
    }
}


// ============================================================
// HISTORY
// ============================================================

function setupHistory() {

    const historyButton =
        getElement(
            "historyButton",
            "history-btn",
            "historyBtn"
        );


    if (historyButton) {

        historyButton.addEventListener(
            "click",
            function () {

                loadPredictionHistory();
            }
        );
    }


    // Load history automatically if user is logged in

    if (currentUser) {

        loadPredictionHistory();
    }
}


// ============================================================
// LOAD PREDICTION HISTORY
// ============================================================

async function loadPredictionHistory() {

    const historyContainer =
        getElement(
            "predictionHistory",
            "prediction-history",
            "historyList",
            "history-list"
        );


    if (!historyContainer) {
        return;
    }


    let url =
        `${API_BASE_URL}/predictions`;


    if (
        currentUser &&
        currentUser.email
    ) {

        url +=
            `?email=${encodeURIComponent(
                currentUser.email
            )}`;
    }


    try {

        const response =
            await fetch(url);


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                data.error ||
                "Could not load history."
            );
        }


        renderHistory(
            data.predictions || [],
            historyContainer
        );


    } catch (error) {

        console.error(
            "History error:",
            error
        );


        historyContainer.innerHTML =
            `
            <div class="history-error">
                Unable to load prediction history.
            </div>
            `;
    }
}


// ============================================================
// RENDER HISTORY
// ============================================================

function renderHistory(
    predictions,
    container
) {

    if (!predictions.length) {

        container.innerHTML =
            `
            <div class="no-history">
                No predictions yet.
            </div>
            `;

        return;
    }


    container.innerHTML = "";


    predictions.forEach(
        function (prediction) {

            const item =
                document.createElement(
                    "div"
                );


            item.className =
                "history-item";


            item.innerHTML =
                `
                <div class="history-animal">
                    ${escapeHTML(
                        capitalize(
                            prediction.animal
                        )
                    )}
                </div>

                <div class="history-disease">
                    ${escapeHTML(
                        formatDiseaseName(
                            prediction.disease
                        )
                    )}
                </div>

                <div class="history-confidence">
                    ${escapeHTML(
                        String(
                            prediction.confidence
                        )
                    )}%
                </div>

                <div class="history-date">
                    ${formatDate(
                        prediction.created_at
                    )}
                </div>
                `;


            container.appendChild(
                item
            );
        }
    );
}


// ============================================================
// MESSAGE
// ============================================================

function showMessage(
    message,
    type = "info"
) {

    let messageElement =
        getElement(
            "message",
            "statusMessage",
            "status-message",
            "alert"
        );


    if (!messageElement) {

        messageElement =
            document.createElement(
                "div"
            );

        messageElement.id =
            "vetderma-message";


        document.body.appendChild(
            messageElement
        );
    }


    messageElement.innerText =
        message;


    messageElement.className =
        `vetderma-message ${type}`;


    messageElement.style.display =
        "block";


    setTimeout(
        function () {

            if (
                messageElement &&
                messageElement.parentNode
            ) {

                messageElement.style.display =
                    "none";
            }

        },
        5000
    );
}


// ============================================================
// DISEASE NAME FORMATTING
// ============================================================

function formatDiseaseName(
    disease
) {

    if (!disease) {
        return "";
    }


    return String(disease)
        .replace(/_/g, " ")
        .replace(/-/g, " ")
        .replace(/\b\w/g, function (letter) {
            return letter.toUpperCase();
        });
}


// ============================================================
// CAPITALIZE
// ============================================================

function capitalize(value) {

    if (!value) {
        return "";
    }


    return String(value)
        .charAt(0)
        .toUpperCase()
        +
        String(value)
            .slice(1);
}


// ============================================================
// FORMAT DATE
// ============================================================

function formatDate(
    value
) {

    if (!value) {
        return "";
    }


    try {

        const date =
            new Date(value);


        return date.toLocaleString();

    } catch (error) {

        return value;
    }
}


// ============================================================
// ESCAPE HTML
// ============================================================

function escapeHTML(
    value
) {

    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}


// ============================================================
// RESTORE RESULT WHEN PAGE LOADS
// ============================================================

document.addEventListener(
    "DOMContentLoaded",
    function () {

        setTimeout(
            function () {

                restoreLastPrediction();

                updateUserDisplay();

            },
            100
        );
    }
);


// ============================================================
// IMPORTANT SCROLL PROTECTION
// ============================================================
//
// There is intentionally NO window scroll handler here.
//
// The prediction result should remain in the DOM when the
// user scrolls.
//
// Do not use:
// window.onscroll = ...
//
// to hide the result.
//
// Do not set:
// result.style.display = "none"
//
// when scrolling.
//
// ============================================================


// ============================================================
// GLOBAL FUNCTIONS
// ============================================================
//
// These make the functions available to existing HTML
// buttons that use onclick="...".
//
// ============================================================

window.selectAnimal =
    selectAnimal;

window.runPrediction =
    runPrediction;

window.loginUser =
    loginUser;

window.registerUser =
    registerUser;

window.logoutUser =
    logoutUser;

window.loadPredictionHistory =
    loadPredictionHistory;

window.enterApp =
    function () {

        const authScreen =
            getElement(
                "auth-screen"
            );

        const appScreen =
            getElement(
                "app-screen"
            );


        if (authScreen) {

            authScreen.style.display =
                "none";
        }


        if (appScreen) {

            appScreen.style.display =
                "block";
        }


        loadSavedUser();

        updateUserDisplay();

        loadPredictionHistory();
    };


// ============================================================
// END OF SCRIPT
// ============================================================