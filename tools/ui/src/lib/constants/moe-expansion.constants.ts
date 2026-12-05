import { STORAGE_APP_NAME } from './storage.constants';

export type MoeExpansionMode = 'default' | 'static' | 'liquid' | 'off';
export type MoeAttnFilter = 'all' | 'full' | 'linear';

export interface MoeExpansionSettings {
	mode: MoeExpansionMode;
	// static expansion
	experts: number;
	threshold: number;
	layerStart: number;
	layerEnd: number;
	// liquid expansion
	liquidRules: string;
	liquidIndex: string;
	// expansion scope
	attnFilter: MoeAttnFilter;
	// pause the expansion while processing the prompt (prefill); applies to
	// generation only
	noPrefill: boolean;
}

export const MOE_MODES: Array<{ label: string; value: MoeExpansionMode }> = [
	{ label: 'Default', value: 'default' },
	{ label: 'Static', value: 'static' },
	{ label: 'Liquid', value: 'liquid' },
	{ label: 'Off', value: 'off' }
];

export const MOE_ATTN_FILTERS: Array<{ label: string; value: MoeAttnFilter }> = [
	{ label: 'All layers', value: 'all' },
	{ label: 'Full attention only', value: 'full' },
	{ label: 'Linear attention only', value: 'linear' }
];

export const MOE_LIQUID_INDEXES = ['tail_rel', 'tail', 'entropy', 'kept_entropy', 'eff'];

/** Defaults mirror the AgrillaMoE calibrated Qwen4-35B-A3B static profile */
export const MOE_DEFAULT_SETTINGS: MoeExpansionSettings = {
	mode: 'default',
	experts: 20,
	threshold: 0.8,
	layerStart: 25,
	layerEnd: 39,
	liquidRules: '2-13:0.8:0.7:10,14-27:0.6:0.6:12,28-39:0.5:0.5:20',
	liquidIndex: 'tail_rel',
	attnFilter: 'all',
	noPrefill: false
};

export const MOE_EXPANSION_LOCALSTORAGE_KEY = `${STORAGE_APP_NAME}.moeExpansionDefault`;
