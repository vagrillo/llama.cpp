<script lang="ts">
	import { Check, Settings2, Zap } from '@lucide/svelte';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';
	import { ICON_CLASS_DEFAULT } from '$lib/constants';
	import { useMoeMenu } from '$lib/hooks/use-moe-menu.svelte';
	import ChatFormActionMoeSettingsDialog from './ChatFormActionMoeSettingsDialog.svelte';

	const moe = useMoeMenu();

	let settingsOpen = $state(false);
</script>

<DropdownMenu.Sub>
	<DropdownMenu.SubTrigger class="flex cursor-pointer items-center gap-2">
		<Zap class="{ICON_CLASS_DEFAULT} shrink-0 {moe.isActive ? 'text-amber-500' : 'text-muted-foreground'}" />

		<span
			class="text-sm inline-flex gap-2 {!moe.isActive ? 'text-muted-foreground' : ''}"
		>
			Turbo MoE

			<span class="capitalize text-muted-foreground">
				{moe.modeLabel(moe.mode)}
			</span>
		</span>
	</DropdownMenu.SubTrigger>

	<DropdownMenu.SubContent
		class="w-60 bg-popover p-1.5 text-popover-foreground shadow-md outline-none"
	>
		{#each moe.modes as m (m.value)}
			<DropdownMenu.Item
				class="flex w-full cursor-pointer items-center gap-3 rounded-md px-2 py-1.75 text-left text-sm transition-colors hover:bg-accent {moe.isSelected(
					m.value
				)
					? 'bg-accent'
					: ''}"
				onclick={() => moe.select(m.value)}
			>
				{#if moe.isSelected(m.value)}
					<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
				{:else}
					<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
				{/if}

				<span class="flex-1">{m.label}</span>
			</DropdownMenu.Item>
		{/each}

		<DropdownMenu.Separator class="my-1 h-px bg-border" />

		<DropdownMenu.Item
			class="flex w-full cursor-pointer items-center gap-3 rounded-md px-2 py-1.75 text-left text-sm transition-colors hover:bg-accent"
			onclick={() => (settingsOpen = true)}
		>
			<Settings2 class="{ICON_CLASS_DEFAULT} shrink-0 text-muted-foreground" />

			<span class="flex-1">Customize…</span>
		</DropdownMenu.Item>
	</DropdownMenu.SubContent>
</DropdownMenu.Sub>

<ChatFormActionMoeSettingsDialog bind:open={settingsOpen} />
