export type IdentitySession = {
  accessToken: string;
  subject: string;
  displayName: string;
  expiresAt: number;
};

type GoogleCodeResponse = {
  code?: string;
  error?: string;
};

type GoogleCodeClient = {
  requestCode(): void;
};

type GoogleAccounts = {
  oauth2: {
    initCodeClient(options: {
      client_id: string;
      scope: string;
      ux_mode: "popup";
      callback(response: GoogleCodeResponse): void;
      error_callback?(error: { type: string }): void;
    }): GoogleCodeClient;
  };
};

declare global {
  interface Window {
    google?: { accounts: GoogleAccounts };
  }
}

const sessionStorageKey = "alumnx.googleSession";
const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "";

export function getGoogleClientId(): string {
  return process.env.NEXT_PUBLIC_OIDC_CLIENT_ID?.trim() ?? "";
}

export function readIdentitySession(): IdentitySession | null {
  const rawSession = window.sessionStorage.getItem(sessionStorageKey);
  if (!rawSession) return null;

  try {
    const value: unknown = JSON.parse(rawSession);
    if (
      typeof value === "object" &&
      value !== null &&
      "accessToken" in value &&
      typeof value.accessToken === "string" &&
      "subject" in value &&
      typeof value.subject === "string" &&
      "displayName" in value &&
      typeof value.displayName === "string" &&
      "expiresAt" in value &&
      typeof value.expiresAt === "number" &&
      value.expiresAt > Date.now()
    ) {
      return value as IdentitySession;
    }
  } catch {
    window.sessionStorage.removeItem(sessionStorageKey);
    return null;
  }

  window.sessionStorage.removeItem(sessionStorageKey);
  return null;
}

export function saveIdentitySession(session: IdentitySession): void {
  window.sessionStorage.setItem(sessionStorageKey, JSON.stringify(session));
}

export function clearIdentitySession(): void {
  window.sessionStorage.removeItem(sessionStorageKey);
}

export async function signInWithGoogle(): Promise<IdentitySession> {
  const clientId = getGoogleClientId();
  if (!clientId) {
    throw new Error("Google sign-in is not configured with a client ID.");
  }
  const code = await requestGoogleAuthorizationCode(clientId);
  const response = await fetch(`${apiBaseUrl}/api/v1/auth/google/exchange`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Requested-With": "XmlHttpRequest",
    },
    body: JSON.stringify({ code }),
  });
  const payload = (await response.json()) as {
    id_token?: string;
    subject?: string;
    display_name?: string | null;
    expires_in?: number;
    detail?: string;
  };
  if (!response.ok) {
    throw new Error(payload.detail ?? "Google sign-in could not be completed.");
  }
  if (
    typeof payload.id_token !== "string" ||
    typeof payload.subject !== "string" ||
    typeof payload.expires_in !== "number" ||
    payload.expires_in <= 0
  ) {
    throw new Error("The sign-in service returned an incomplete session.");
  }
  return {
    accessToken: payload.id_token,
    subject: payload.subject,
    displayName:
      typeof payload.display_name === "string" && payload.display_name
        ? payload.display_name
        : payload.subject,
    expiresAt: Date.now() + payload.expires_in * 1000,
  };
}

function requestGoogleAuthorizationCode(clientId: string): Promise<string> {
  const oauth2 = window.google?.accounts.oauth2;
  if (!oauth2) {
    return Promise.reject(
      new Error("Google sign-in is still loading. Try again in a moment."),
    );
  }

  return new Promise((resolve, reject) => {
    const client = oauth2.initCodeClient({
      client_id: clientId,
      scope: "openid profile email",
      ux_mode: "popup",
      callback(response) {
        if (response.error) {
          reject(new Error("Google did not authorize the sign-in request."));
        } else if (response.code) {
          resolve(response.code);
        } else {
          reject(new Error("Google returned no authorization code."));
        }
      },
      error_callback() {
        reject(new Error("The Google sign-in popup could not be opened."));
      },
    });
    client.requestCode();
  });
}
