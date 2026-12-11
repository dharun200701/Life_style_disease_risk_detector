document.addEventListener("DOMContentLoaded", function () {

    const form = document.getElementById("predictionForm");
    const button = document.getElementById("predictBtn");

    if (form && button) {

        form.addEventListener("submit", function () {

            button.disabled = true;

            button.innerHTML = `
                <span>
                    <span class="loading-spinner" aria-hidden="true"></span>
                    Analyzing Health Data...
                </span>
                <span aria-hidden="true">•••</span>
            `;

        });

    }

});
