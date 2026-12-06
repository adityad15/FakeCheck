document.addEventListener("DOMContentLoaded", function () {
    const tabs = document.querySelectorAll(".tab");
    const forms = document.querySelectorAll(".auth-form");
    const authContainer = document.getElementById("auth-container");
    const startBtn = document.getElementById("start-btn");
    const navLoginBtn = document.getElementById("nav-login-btn");
    const closeAuthBtn = document.getElementById("close-auth-btn");
    const jsClientAlert = document.getElementById("js-client-alert");

    function showAlert(message) {
        if (jsClientAlert) {
            jsClientAlert.textContent = message;
            jsClientAlert.style.display = "block";
        }
    }

    function hideAlert() {
        if (jsClientAlert) {
            jsClientAlert.textContent = "";
            jsClientAlert.style.display = "none";
        }
    }

    function switchTab(tabId) {
        tabs.forEach(t => {
            if (t.getAttribute("data-tab") === tabId) {
                t.classList.add("active");
            } else {
                t.classList.remove("active");
            }
        });

        forms.forEach(f => {
            if (f.id === `${tabId}-form`) {
                f.classList.add("active");
            } else {
                f.classList.remove("active");
            }
        });

        hideAlert();
    }

    // Tab click handlers
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            const tabId = tab.getAttribute("data-tab");
            switchTab(tabId);
        });
    });

    function openAuth(targetTab) {
        if (authContainer) {
            authContainer.classList.add("active");
            if (targetTab) {
                switchTab(targetTab);
            }
        }
    }

    function closeAuth() {
        if (authContainer) {
            authContainer.classList.remove("active");
            hideAlert();
        }
    }

    if (startBtn) {
        startBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            openAuth("login");
        });
    }

    if (navLoginBtn) {
        navLoginBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            openAuth("login");
        });
    }

    if (closeAuthBtn) {
        closeAuthBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            closeAuth();
        });
    }

    // Prevent clicks inside the auth drawer from closing it
    if (authContainer) {
        authContainer.addEventListener("click", function (e) {
            e.stopPropagation();
        });
    }

    // Close when clicking outside
    document.addEventListener("click", function (e) {
        if (authContainer && authContainer.classList.contains("active")) {
            if (!authContainer.contains(e.target) && e.target !== startBtn && e.target !== navLoginBtn) {
                closeAuth();
            }
        }
    });

    // Automatically open drawer if backend sent messages (e.g., error on login or signup)
    if (authContainer) {
        const hasMessages = authContainer.getAttribute("data-has-messages") === "true";
        const activeTab = authContainer.getAttribute("data-active-tab") || "login";
        if (hasMessages) {
            openAuth(activeTab);
        }
    }

    // Client-side validation for Sign Up form
    const signupForm = document.getElementById("signup-form");
    if (signupForm) {
        signupForm.addEventListener("submit", function (e) {
            const usernameInput = document.getElementById("signup-username");
            const passwordInput = document.getElementById("signup-password");
            const confirmInput = document.getElementById("confirm-password");

            const username = usernameInput ? usernameInput.value.trim() : "";
            const password = passwordInput ? passwordInput.value : "";
            const confirmPassword = confirmInput ? confirmInput.value : "";

            if (username.length < 3) {
                e.preventDefault();
                showAlert("Username must be at least 3 characters long.");
                usernameInput.focus();
                return;
            }

            if (password.length < 6) {
                e.preventDefault();
                showAlert("Password must be at least 6 characters long.");
                passwordInput.focus();
                return;
            }

            if (password !== confirmPassword) {
                e.preventDefault();
                showAlert("Passwords do not match. Please verify.");
                confirmInput.focus();
                return;
            }

            hideAlert();
            // Form proceeds with natural POST to Django backend
        });
    }

    // Client-side validation for Login form
    const loginForm = document.getElementById("login-form");
    if (loginForm) {
        loginForm.addEventListener("submit", function (e) {
            const username = document.getElementById("username").value.trim();
            const password = document.getElementById("password").value;

            if (!username || !password) {
                e.preventDefault();
                showAlert("Please enter both username and password.");
                return;
            }

            hideAlert();
            // Form proceeds with natural POST to Django backend
        });
    }
});
