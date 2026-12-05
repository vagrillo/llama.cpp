import { MOE_ATTN_FILTERS, MOE_DEFAULT_SETTINGS, MOE_MODES } from '$lib/constants/moe-expansion.constants';
import type { MoeExpansionMode, MoeExpansionSettings } from '$lib/constants/moe-expansion.constants';
import { conversationsStore } from '$lib/stores';

export interface UseMoeMenuReturn {
	readonly mode: MoeExpansionMode;
	readonly settings: MoeExpansionSettings;
	readonly modes: Array<{ label: string; value: MoeExpansionMode }>;
	readonly attnFilters: Array<{ label: string; value: MoeExpansionSettings['attnFilter'] }>;
	readonly isActive: boolean;
	modeLabel(value: MoeExpansionMode): string;
	isSelected(value: MoeExpansionMode): boolean;
	select(value: MoeExpansionMode): void;
	update(partial: Partial<MoeExpansionSettings>): void;
	resetSettings(): void;
}

/**
 * Shared reactive state and helpers for the Turbo MoE expansion menu
 * (desktop dropdown submenu, mobile sheet section and settings dialog).
 */
export function useMoeMenu(): UseMoeMenuReturn {
	const settings = $derived(conversationsStore.preferences.getMoeExpansion());

	return {
		get mode() {
			return settings.mode;
		},
		get settings() {
			return settings;
		},
		get modes() {
			return MOE_MODES;
		},
		get attnFilters() {
			return MOE_ATTN_FILTERS;
		},
		get isActive() {
			return settings.mode !== 'default';
		},
		modeLabel(value: MoeExpansionMode): string {
			return MOE_MODES.find((m) => m.value === value)?.label ?? value;
		},
		isSelected(value: MoeExpansionMode): boolean {
			return settings.mode === value;
		},
		select(value: MoeExpansionMode): void {
			conversationsStore.preferences.setMoeExpansion({ ...settings, mode: value });
		},
		update(partial: Partial<MoeExpansionSettings>): void {
			conversationsStore.preferences.setMoeExpansion({ ...settings, ...partial });
		},
		resetSettings(): void {
			conversationsStore.preferences.setMoeExpansion({ ...MOE_DEFAULT_SETTINGS });
		}
	};
}
