import { expect, test, type Page, type Request, type Route } from "@playwright/test";
import path from "node:path";

const htmlPath = `file://${path.resolve(__dirname, "../../conversation_test.html")}`;
const apiBase = "http://127.0.0.1:9876";

type CapturedRequest = {
  method: string;
  url: string;
  body: unknown;
};

const sampleCitation = {
  document_id: "ada-warning-signs-symptoms-001",
  source_id: "ada",
  title: "Warning Signs and Symptoms of Diabetes",
  url: "https://diabetes.org/about-diabetes/warning-signs-symptoms",
  score: 0.2493,
  excerpt: "Common symptoms of diabetes include urinating often and feeling very thirsty.",
  topic: "symptoms",
  language: "en",
};

async function openHarness(page: Page) {
  await page.goto(htmlPath);
  await page.getByLabel("API base").fill(apiBase);
}

async function captureJsonRequest(request: Request): Promise<CapturedRequest> {
  return {
    method: request.method(),
    url: request.url(),
    body: request.postData() ? request.postDataJSON() : null,
  };
}

async function mockApi(
  page: Page,
  handler: (route: Route, request: Request) => Promise<void> | void,
) {
  await page.route(`${apiBase}/**`, handler);
}

test.describe("conversation_test.html", () => {
  test("Given the page opens, Then defaults support dry-run conversation testing", async ({ page }) => {
    await openHarness(page);

    await expect(page).toHaveTitle("Diabetes RAG - Conversaciones");
    await expect(page.getByRole("heading", { name: "Conversaciones RAG" })).toBeVisible();
    await expect(page.getByLabel("API base")).toHaveValue(apiBase);
    await expect(page.getByLabel("top_k")).toHaveValue("4");
    await expect(page.getByRole("checkbox", { name: "dry_run" })).toBeChecked();
    await expect(page.getByLabel("Mensaje")).toHaveValue("What are common diabetes symptoms?");
    await expect(page.getByTestId("debug")).toHaveText("{}");
  });

  test("Given no session exists, When creating one, Then it stores the id and resets dynamic panels", async ({
    page,
  }) => {
    await mockApi(page, async (route, request) => {
      expect(request.method()).toBe("POST");
      expect(request.url()).toBe(`${apiBase}/sessions`);
      await route.fulfill({ status: 201, json: { session_id: "session-001" } });
    });
    await openHarness(page);
    await page.getByTestId("conversation").evaluate((node) => {
      node.textContent = "old conversation";
    });

    await page.getByRole("button", { name: "Crear sesión" }).click();

    await expect(page.getByLabel("Session ID")).toHaveValue("session-001");
    await expect(page.getByTestId("conversation")).toBeEmpty();
    await expect(page.getByTestId("citations")).toContainText("Sin citas recuperadas.");
    await expect(page.getByTestId("debug")).toContainText('"session_id": "session-001"');
    await expect(page.getByTestId("status")).toHaveText("Sesión creada.");
  });

  test("Given a stored session, When loading it, Then user and assistant messages render in order", async ({
    page,
  }) => {
    await mockApi(page, async (route, request) => {
      expect(request.method()).toBe("GET");
      expect(request.url()).toBe(`${apiBase}/sessions/session-abc`);
      await route.fulfill({
        status: 200,
        json: {
          session_id: "session-abc",
          created_at: "2026-06-21 10:00:00",
          messages: [
            {
              id: 1,
              role: "user",
              content: "What is A1C?",
              created_at: "2026-06-21 10:01:00",
            },
            {
              id: 2,
              role: "assistant",
              content: "A1C reflects average blood glucose over two to three months.",
              created_at: "2026-06-21 10:01:03",
            },
          ],
        },
      });
    });
    await openHarness(page);
    await page.getByLabel("Session ID").fill("session-abc");

    await page.getByRole("button", { name: "Cargar" }).click();

    const messages = page.locator(".message");
    await expect(messages).toHaveCount(2);
    await expect(messages.nth(0).locator(".role")).toHaveText("user");
    await expect(messages.nth(0)).toContainText("What is A1C?");
    await expect(messages.nth(1).locator(".role")).toHaveText("assistant");
    await expect(messages.nth(1)).toContainText("average blood glucose");
    await expect(page.getByTestId("status")).toHaveText("Sesión cargada.");
  });

  test("Given no session id, When loading, Then no API request is made and validation appears", async ({
    page,
  }) => {
    let requests = 0;
    await mockApi(page, async (route) => {
      requests += 1;
      await route.fulfill({ status: 500, json: { detail: "Should not be called" } });
    });
    await openHarness(page);

    await page.getByRole("button", { name: "Cargar" }).click();

    expect(requests).toBe(0);
    await expect(page.getByTestId("status")).toHaveText("Indica un session_id.");
    await expect(page.getByTestId("status")).toHaveClass(/error/);
  });

  test("Given chat settings, When sending a dry-run message, Then the request contract and UI are correct", async ({
    page,
  }) => {
    const captured: CapturedRequest[] = [];
    await mockApi(page, async (route, request) => {
      captured.push(await captureJsonRequest(request));
      await route.fulfill({
        status: 200,
        json: {
          session_id: "session-chat-1",
          answer: "Dry run: LLM call skipped.",
          citations: [sampleCitation],
          prompt: "Retrieved ADA context: symptoms",
          dry_run: true,
          safety_note: "Informacion educativa basada en fuentes ADA recuperadas.",
        },
      });
    });
    await openHarness(page);
    await page.getByLabel("Session ID").fill("existing-session");
    await page.getByLabel("top_k").fill("2");
    await page.getByLabel("Mensaje").fill("What are common diabetes symptoms?");

    await page.getByRole("button", { name: "Enviar" }).click();

    expect(captured).toEqual([
      {
        method: "POST",
        url: `${apiBase}/chat`,
        body: {
          session_id: "existing-session",
          message: "What are common diabetes symptoms?",
          top_k: 2,
          dry_run: true,
        },
      },
    ]);
    await expect(page.getByLabel("Session ID")).toHaveValue("session-chat-1");
    await expect(page.locator(".message.user")).toContainText("What are common diabetes symptoms?");
    await expect(page.locator(".message.assistant")).toContainText("Dry run: LLM call skipped.");
    await expect(page.getByTestId("citations")).toContainText("Warning Signs and Symptoms of Diabetes");
    await expect(page.getByTestId("citations")).toContainText("score 0.2493");
    await expect(page.getByTestId("debug")).toContainText('"dry_run": true');
    await expect(page.getByTestId("status")).toHaveText("Respuesta recibida.");
  });

  test("Given dry-run is disabled, When sending a message, Then chat payload asks the real LLM path", async ({
    page,
  }) => {
    let body: unknown;
    await mockApi(page, async (route, request) => {
      body = request.postDataJSON();
      await route.fulfill({
        status: 200,
        json: {
          session_id: "session-real-llm",
          answer: "Common symptoms include urinating often and thirst [1].",
          citations: [sampleCitation],
          prompt: null,
          dry_run: false,
          safety_note: "Informacion educativa.",
        },
      });
    });
    await openHarness(page);
    await page.getByRole("checkbox", { name: "dry_run" }).uncheck();

    await page.getByRole("button", { name: "Enviar" }).click();

    expect(body).toMatchObject({ dry_run: false, session_id: null });
    await expect(page.locator(".message.assistant")).toContainText("Common symptoms include");
    await expect(page.getByTestId("debug")).toContainText('"dry_run": false');
  });

  test("Given a chat response without citations, Then the empty-citations state is explicit", async ({
    page,
  }) => {
    await mockApi(page, async (route) => {
      await route.fulfill({
        status: 200,
        json: {
          session_id: "session-no-citations",
          answer: "No encontre contexto suficiente.",
          citations: [],
          prompt: "No retrieved ADA context.",
          dry_run: true,
          safety_note: "Informacion educativa.",
        },
      });
    });
    await openHarness(page);

    await page.getByRole("button", { name: "Enviar" }).click();

    await expect(page.locator(".message.assistant")).toContainText("No encontre contexto suficiente.");
    await expect(page.getByTestId("citations")).toContainText("Sin citas recuperadas.");
  });

  test("Given a 503 chat response, Then the user message remains and the error is visible", async ({
    page,
  }) => {
    await mockApi(page, async (route) => {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({
          detail: "No LLM provider configured. Use dry_run=true to inspect prompt and context.",
        }),
      });
    });
    await openHarness(page);
    await page.getByRole("checkbox", { name: "dry_run" }).uncheck();

    await page.getByRole("button", { name: "Enviar" }).click();

    await expect(page.locator(".message.user")).toContainText("What are common diabetes symptoms?");
    await expect(page.locator(".message.assistant")).toHaveCount(0);
    await expect(page.getByTestId("status")).toContainText("503");
    await expect(page.getByTestId("status")).toContainText("No LLM provider configured");
    await expect(page.getByTestId("status")).toHaveClass(/error/);
  });

  test("Given a session id, When deleting it, Then local conversation state is cleared", async ({ page }) => {
    await mockApi(page, async (route, request) => {
      expect(request.method()).toBe("DELETE");
      expect(request.url()).toBe(`${apiBase}/sessions/session-delete`);
      await route.fulfill({ status: 204 });
    });
    await openHarness(page);
    await page.getByLabel("Session ID").fill("session-delete");
    await page.getByTestId("conversation").evaluate((node) => {
      node.textContent = "conversation to clear";
    });

    await page.getByRole("button", { name: "Borrar sesión" }).click();

    await expect(page.getByLabel("Session ID")).toBeEmpty();
    await expect(page.getByTestId("conversation")).toBeEmpty();
    await expect(page.getByTestId("debug")).toHaveText("{}");
    await expect(page.getByTestId("status")).toHaveText("Sesión borrada.");
  });

  test("Given a session id with spaces and slash, When loading, Then the path is encoded", async ({
    page,
  }) => {
    let requestedUrl = "";
    await mockApi(page, async (route, request) => {
      requestedUrl = request.url();
      await route.fulfill({
        status: 200,
        json: {
          session_id: "abc / 123",
          created_at: "2026-06-21 10:00:00",
          messages: [],
        },
      });
    });
    await openHarness(page);
    await page.getByLabel("Session ID").fill("abc / 123");

    await page.getByRole("button", { name: "Cargar" }).click();

    expect(requestedUrl).toBe(`${apiBase}/sessions/abc%20%2F%20123`);
    await expect(page.getByTestId("status")).toHaveText("Sesión cargada.");
  });

  test("Given mobile viewport, Then the harness remains usable", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await openHarness(page);

    await expect(page.getByRole("heading", { name: "Conversaciones RAG" })).toBeVisible();
    await expect(page.getByLabel("API base")).toBeVisible();
    await expect(page.getByLabel("Mensaje")).toBeVisible();
    await expect(page.getByRole("button", { name: "Enviar" })).toBeVisible();
  });
});
