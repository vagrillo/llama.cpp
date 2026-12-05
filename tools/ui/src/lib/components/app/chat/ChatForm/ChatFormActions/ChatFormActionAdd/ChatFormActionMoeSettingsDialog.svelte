<script lang="ts">
	import * as Dialog from '$lib/components/ui/dialog';
	import { Input } from '$lib/components/ui/input';
	import { Button } from '$lib/components/ui/button';
	import { Checkbox } from '$lib/components/ui/checkbox';
	import { Label } from '$lib/components/ui/label';
	import { MOE_LIQUID_INDEXES } from '$lib/constants/moe-expansion.constants';
	import { useMoeMenu } from '$lib/hooks/use-moe-menu.svelte';

	interface Props {
		open?: boolean;
	}

	let { open = $bindable(false) }: Props = $props();

	const moe = useMoeMenu();

	// local form state: synced from the store when the dialog opens, applied on Save
	let experts = $state(20);
	let threshold = $state(0.8);
	let layerStart = $state(25);
	let layerEnd = $state(39);
	let liquidRules = $state('');
	let liquidIndex = $state('tail_rel');
	let attnFilter = $state<'all' | 'full' | 'linear'>('all');
	let noPrefill = $state(false);

	const inputClass =
		'h-11 w-full rounded-md border border-input bg-background px-3 text-sm';
	const labelClass = 'mb-1.5 block text-xs font-medium text-muted-foreground';

	$effect(() => {
		if (open) {
			experts = moe.settings.experts;
			threshold = moe.settings.threshold;
			layerStart = moe.settings.layerStart;
			layerEnd = moe.settings.layerEnd;
			liquidRules = moe.settings.liquidRules;
			liquidIndex = moe.settings.liquidIndex;
			attnFilter = moe.settings.attnFilter;
			noPrefill = moe.settings.noPrefill;
		}
	});

	function save() {
		moe.update({
			experts: Math.max(2, Math.round(Number(experts) || 20)),
			threshold: Math.min(10, Math.max(0, Number(threshold) || 0.8)),
			layerStart: Math.max(0, Math.round(Number(layerStart) || 0)),
			layerEnd: Math.max(0, Math.round(Number(layerEnd) || 39)),
			liquidRules: String(liquidRules).trim(),
			liquidIndex: String(liquidIndex).trim() || 'tail_rel',
			attnFilter,
			noPrefill
		});
		open = false;
	}
</script>

<Dialog.Root bind:open>
	<Dialog.Content class="max-h-[85vh] overflow-y-auto sm:max-w-md">
		<Dialog.Header>
			<Dialog.Title>Turbo MoE settings</Dialog.Title>
			<Dialog.Description>
				Per-request expert expansion parameters (AgrillaMoE)
			</Dialog.Description>
		</Dialog.Header>

		<div class="grid grid-cols-2 gap-3">
			<div>
				<label class={labelClass} for="moe-experts">Experts (N)</label>
				<Input id="moe-experts" type="number" min="2" class={inputClass} bind:value={experts} />
			</div>

			<div>
				<label class={labelClass} for="moe-threshold">Threshold</label>
				<Input id="moe-threshold" type="number" step="0.05" min="0" class={inputClass} bind:value={threshold} />
			</div>

			<div>
				<label class={labelClass} for="moe-layer-start">Layer start</label>
				<Input id="moe-layer-start" type="number" min="0" class={inputClass} bind:value={layerStart} />
			</div>

			<div>
				<label class={labelClass} for="moe-layer-end">Layer end</label>
				<Input id="moe-layer-end" type="number" min="0" class={inputClass} bind:value={layerEnd} />
			</div>
		</div>

		<div class="mt-3">
			<label class={labelClass} for="moe-attn">Attention filter</label>
			<select id="moe-attn" class={inputClass} bind:value={attnFilter}>
				{#each moe.attnFilters as f (f.value)}
					<option value={f.value}>{f.label}</option>
				{/each}
			</select>
		</div>

		<div class="mt-3">
			<label class={labelClass} for="moe-liquid-index">Liquid index</label>
			<select id="moe-liquid-index" class={inputClass} bind:value={liquidIndex}>
				{#each MOE_LIQUID_INDEXES as idx (idx)}
					<option value={idx}>{idx}</option>
				{/each}
			</select>
		</div>

		<div class="mt-3">
			<label class={labelClass} for="moe-liquid-rules">Liquid rules (layers:T0:Tn:topE, ...)</label>
			<Input id="moe-liquid-rules" class={inputClass} placeholder="2-13:0.8:0.7:10,14-27:0.6:0.6:12,28-39:0.5:0.5:20" bind:value={liquidRules} />
		</div>

		<div class="mt-4 flex h-11 items-center gap-3">
			<Checkbox
				id="moe-no-prefill"
				checked={noPrefill}
				onCheckedChange={(v) => (noPrefill = v === true)}
			/>

			<Label class="text-sm font-normal" for="moe-no-prefill">
				Disable expansion during prefill (prompt processing)
			</Label>
		</div>

		<Dialog.Footer class="mt-4 flex-row gap-2">
			<Button class="h-11 flex-1" onclick={save}>Save</Button>
			<Button
				class="h-11"
				variant="outline"
				onclick={() => {
					moe.resetSettings();
					open = false;
				}}
			>
				Reset
			</Button>
		</Dialog.Footer>
	</Dialog.Content>
</Dialog.Root>
